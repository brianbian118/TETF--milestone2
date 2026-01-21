import logging
from tqdm import tqdm

import cupy as cp
import cupyx.scipy.sparse as cpsp
from cupyx.scipy.sparse.linalg import LinearOperator, splu

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

logger = logging.getLogger(__name__)

class BasePreconditioner:
    """
    Abstract base class for preconditioners
    """
    def as_linear_operator(self) -> LinearOperator:
        raise NotImplementedError("Subclasses must implement as_linear_operator()")


class JacobiPreconditioner(BasePreconditioner):
    """
    Diagonal (Jacobi) preconditioner M ≈ D^{-1}.
    """
    def __init__(self, A: cpsp.spmatrix):
        diag = A.diagonal()
        eps = 1e-12
        inv_diag = 1.0 / (diag + eps)
        self._inv_diag = cp.asarray(inv_diag)

    def as_linear_operator(self) -> LinearOperator:
        n = self._inv_diag.size
        def matvec(x):
            return self._inv_diag * x
        return LinearOperator((n, n), matvec=matvec, dtype=self._inv_diag.dtype)


class ILUPreconditioner(BasePreconditioner):
    """
    Incomplete LU preconditioner via SciPy on CPU, with GPU-friendly matvec.
    Falls back to Jacobi if factorization fails.
    """
    def __init__(self, A: cpsp.spmatrix, drop_tol: float = 1e-3, fill_factor: float = 10):
        self.shape = A.shape
        self._ilu = None
        self._inv_diag = None
        
        try:
            from scipy.sparse.linalg import spilu
            from scipy.sparse import csc_matrix
            import gc
            
            # Check matrix size and warn if it's very large
            n = A.shape[0]
            nnz = A.nnz
            estimated_mem_gb = (nnz * fill_factor * 16) / (1024**3)  # Rough estimate
            
            if estimated_mem_gb > 8:  # If estimated memory > 8GB, use more aggressive settings
                logger.warning(f"Large matrix detected (n={n}, nnz={nnz}). Estimated ILU memory: {estimated_mem_gb:.1f} GB")
                drop_tol = max(drop_tol, 1e-2)  # More aggressive dropping
                fill_factor = min(fill_factor, 5)  # Reduce fill
                logger.info(f"Adjusting ILU parameters: drop_tol={drop_tol}, fill_factor={fill_factor}")
            
            # Try to transfer matrix to CPU with memory management
            logger.info(f"Transferring matrix to CPU (n={n}, nnz={nnz})")
            A_cpu = csc_matrix(A.get())
            
            # Force garbage collection before ILU
            gc.collect()
            
            logger.info(f"Building ILU factorization...")
            self._ilu = spilu(A_cpu, drop_tol=drop_tol, fill_factor=fill_factor)
            logger.info("ILU built successfully: drop_tol=%g, fill_factor=%g", drop_tol, fill_factor)
            
            # Clean up CPU matrix
            del A_cpu
            gc.collect()
            
        except MemoryError as e:
            logger.error("ILU failed due to memory error, falling back to Jacobi")
            self._ilu = None
        except Exception as e:
            logger.warning("ILU failed (%s), falling back to Jacobi", e)
            self._ilu = None
        
        # If ILU failed, set up Jacobi fallback
        if self._ilu is None:
            logger.info("Setting up Jacobi preconditioner as fallback")
            diag = A.diagonal()
            inv_diag = 1.0 / (diag + 1e-12)
            self._inv_diag = cp.asarray(inv_diag)

    def as_linear_operator(self) -> LinearOperator:
        n, _ = self.shape
        if self._ilu is None:
            def matvec(x):
                return self._inv_diag * x
            return LinearOperator((n, n), matvec=matvec, dtype=self._inv_diag.dtype)

        def matvec(x):
            # _ilu.solve accepts numpy array; convert back and forth
            x_cpu = cp.asnumpy(x)
            y_cpu = self._ilu.solve(x_cpu)
            return cp.asarray(y_cpu)

        return LinearOperator(self.shape, matvec=matvec, dtype=cp.complex128)


class BlockJacobiPreconditioner(BasePreconditioner):
    """
    Block-Jacobi: sparse LU on GPU for each diagonal block.
    """
    def __init__(self, A: cpsp.spmatrix, block_size: int = 512):
        n = A.shape[0]
        self.blocks = []  # list of (start, end, lu_factor)
        for start in tqdm(range(0, n, block_size), desc="BlockJacobi setup", leave=False):
            end = min(n, start + block_size)
            block = A[start:end, start:end].tocsc()
            lu = splu(block)
            self.blocks.append((start, end, lu))
        self.shape = A.shape
        logger.info("BlockJacobi: %d blocks of size~%d", len(self.blocks), block_size)

    def as_linear_operator(self) -> LinearOperator:
        def matvec(x):
            y = cp.zeros_like(x)
            for start, end, lu in self.blocks:
                x_seg = x[start:end]
                # solve on GPU
                y_seg = lu.solve(x_seg)
                y[start:end] = y_seg
            return y

        return LinearOperator(self.shape, matvec=matvec, dtype=cp.complex128)


class OverlappingSchwarzPreconditioner(BasePreconditioner):
    """
    Additive Schwarz with overlap: sparse LU on overlapping subdomains.
    """
    def __init__(self, A: cpsp.spmatrix, block_size: int = 512, overlap: int = 64):
        n = A.shape[0]
        self.blocks = []
        for i in tqdm(range(0, n, block_size), desc="Schwarz setup", leave=False):
            start = max(0, i - overlap)
            end = min(n, i + block_size + overlap)
            block = A[start:end, start:end].tocsc()
            lu = splu(block)
            self.blocks.append((start, end, lu))
        self.shape = A.shape
        logger.info(
            "Schwarz: %d blocks, size~%d, overlap=%d",
            len(self.blocks), block_size, overlap
        )

    def as_linear_operator(self) -> LinearOperator:
        def matvec(x):
            y = cp.zeros_like(x)
            for start, end, lu in self.blocks:
                x_seg = x[start:end]
                y_seg = lu.solve(x_seg)
                y[start:end] += y_seg
            return y

        return LinearOperator(self.shape, matvec=matvec, dtype=cp.complex128)


class PreconditionerFactory:
    """
    Factory to create preconditioners: 'jacobi', 'ilu', 'block_jacobi', 'schwarz'.
    """
    @staticmethod
    def create(kind: str, A: cpsp.spmatrix, **kwargs) -> BasePreconditioner:
        k = kind.lower()
        n = A.shape[0]
        nnz = A.nnz
        
        if k == 'jacobi':
            return JacobiPreconditioner(A)
        elif k == 'ilu':
            # Automatically adjust ILU parameters based on matrix size
            drop_tol = kwargs.get('drop_tol', 1e-3)
            fill_factor = kwargs.get('fill_factor', 10)
            
            # For large matrices, use more conservative settings
            if n > 100000:  # Large matrix
                drop_tol = max(drop_tol, 1e-2)
                fill_factor = min(fill_factor, 5)
                logger.info(f"Large matrix detected (n={n}), using conservative ILU settings")
            elif n > 500000:  # Very large matrix
                drop_tol = max(drop_tol, 5e-2)
                fill_factor = min(fill_factor, 3)
                logger.info(f"Very large matrix detected (n={n}), using very conservative ILU settings")
            
            return ILUPreconditioner(
                A,
                drop_tol=drop_tol,
                fill_factor=fill_factor
            )
        elif k in ('block_jacobi', 'blockjacobi'):
            # Adjust block size based on matrix size
            default_block_size = min(512, max(64, n // 100))
            return BlockJacobiPreconditioner(
                A,
                block_size=kwargs.get('block_size', default_block_size)
            )
        elif k in ('schwarz', 'overlap', 'additive_schwarz'):
            # Adjust block size and overlap based on matrix size
            default_block_size = min(512, max(64, n // 100))
            default_overlap = min(64, default_block_size // 8)
            return OverlappingSchwarzPreconditioner(
                A,
                block_size=kwargs.get('block_size', default_block_size),
                overlap=kwargs.get('overlap', default_overlap)
            )
        else:
            logger.warning("Unknown preconditioner '%s', defaulting to Jacobi", kind)
            return JacobiPreconditioner(A)

    @staticmethod
    def estimate_memory_and_suggest(A: cpsp.spmatrix, target_preconditioner: str = 'ilu') -> tuple[str, dict]:
        """
        Estimate memory requirements and suggest appropriate preconditioner type and parameters.
        
        Returns:
            tuple: (suggested_preconditioner_type, suggested_params)
        """
        n = A.shape[0]
        nnz = A.nnz
        
        # Estimate available memory (rough heuristic)
        if PSUTIL_AVAILABLE:
            available_mem_gb = psutil.virtual_memory().available / (1024**3)
        else:
            # Conservative fallback estimate
            available_mem_gb = 8.0  # Assume 8GB available
            logger.warning("psutil not available, using conservative memory estimate")
        
        # Estimate ILU memory requirements (very rough)
        # ILU typically needs 2-10x the original matrix memory
        matrix_mem_gb = (nnz * 16) / (1024**3)  # 16 bytes per complex entry
        ilu_mem_estimate_gb = matrix_mem_gb * 8  # Conservative estimate
        
        logger.info(f"Matrix: n={n}, nnz={nnz}, estimated size={matrix_mem_gb:.2f} GB")
        logger.info(f"Available memory: {available_mem_gb:.2f} GB")
        logger.info(f"Estimated ILU memory: {ilu_mem_estimate_gb:.2f} GB")
        
        if target_preconditioner.lower() == 'ilu':
            if ilu_mem_estimate_gb > available_mem_gb * 0.5:  # Use only 50% of available memory
                logger.warning("ILU may not fit in memory, suggesting alternative")
                if n > 100000:
                    return 'block_jacobi', {'block_size': min(512, max(64, n // 200))}
                else:
                    return 'jacobi', {}
            elif ilu_mem_estimate_gb > available_mem_gb * 0.2:  # Conservative if using >20%
                return 'ilu', {'drop_tol': 1e-2, 'fill_factor': 3}
            else:
                return 'ilu', {'drop_tol': 1e-3, 'fill_factor': 5}
        
        return target_preconditioner, {}

    @staticmethod
    def create_smart(A: cpsp.spmatrix, preferred: str = 'ilu', **kwargs) -> BasePreconditioner:
        """
        Create a preconditioner with automatic parameter adjustment based on memory constraints.
        """
        suggested_type, suggested_params = PreconditionerFactory.estimate_memory_and_suggest(A, preferred)
        
        # Merge user params with suggested params (user params take precedence)
        final_params = {**suggested_params, **kwargs}
        
        logger.info(f"Creating {suggested_type} preconditioner with params: {final_params}")
        return PreconditionerFactory.create(suggested_type, A, **final_params)
# usage example:
        # "preconditioner": {"type": "none", "params": {}}
        # "preconditioner": {"type": "jacobi", "params": {}}
        # "preconditioner": {"type": "ilu", "params": {"drop_tol": 1e-3, "fill_factor": 10}}
        # "preconditioner": {"type": "block_jacobi", "params": {"block_size": 512}}
        # "preconditioner": {"type": "schwarz", "params": {"block_size": 512, "overlap": 64}}
        # "preconditioner": {"type": "additive_schwarz", "params": {"block_size": 512, "overlap": 64}}
# Example usage: