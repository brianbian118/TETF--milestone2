import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class SpectralToRGBConverter:
    def __init__(self, step_size=1, debug=False):
        """
        Initialize the converter.
        :param step_size: Integration step size in nm (wavelengths should be in nm).
        :param debug: If True, print debugging information.
        """
        self.step_size = step_size
        self.debug = debug

    @staticmethod
    def gamma_correction(C):
        """
        Apply gamma correction.
        :param C: Input linear RGB value.
        :return: Gamma-corrected value.
        """
        abs_C = abs(C)
        if abs_C > 0.0031308:
            return 1.055 * (abs_C ** (1.0 / 2.2)) - 0.055
        else:
            return 12.92 * C

    @staticmethod
    def XYZ_to_sRGB(xyz, step_size, debug=False):
        """
        Convert from XYZ to sRGB using a fixed 3x3 matrix, normalizing by step_size.
        Returns values as floats in the [0, 1] range.
        
        :param xyz: List [X, Y, Z].
        :param step_size: Integration step size in nm.
        :param debug: If True, print debugging information.
        :return: np.array of [R, G, B] with values in [0, 1] (np.float32).
        """
        # Normalize integrated XYZ by the step size.
        x = xyz[0] / step_size
        y = xyz[1] / step_size
        z = xyz[2] / step_size
        # Conversion matrix (for D65 illuminant)
        mat3x3 = np.array([
            [3.2406, -1.5372, -0.4986],
            [-0.9689,  1.8758,  0.0415],
            [0.0557, -0.2040,  1.0570]
        ])
        xyz_vec = np.array([x, y, z])
        rgb_linear = np.dot(mat3x3, xyz_vec)
        # Apply gamma correction elementwise.
        rgb_gamma = np.array([SpectralToRGBConverter.gamma_correction(c) for c in rgb_linear])
        rgb_clipped = np.clip(rgb_gamma, 0, 1)
        return rgb_clipped.astype(np.float32)

    @staticmethod
    def xFit_1931(wave, debug=False):
        t1 = (wave - 442.0) * (0.0624 if wave < 442.0 else 0.0374)
        t2 = (wave - 599.8) * (0.0264 if wave < 599.8 else 0.0323)
        t3 = (wave - 501.1) * (0.0490 if wave < 501.1 else 0.0382)
        val = 0.362 * math.exp(-0.5 * t1 * t1) + 1.056 * math.exp(-0.5 * t2 * t2) - 0.065 * math.exp(-0.5 * t3 * t3)
        return val

    @staticmethod
    def yFit_1931(wave, debug=False):
        t1 = (wave - 568.8) * (0.0213 if wave < 568.8 else 0.0247)
        t2 = (wave - 530.9) * (0.0613 if wave < 530.9 else 0.0322)
        val = 0.821 * math.exp(-0.5 * t1 * t1) + 0.286 * math.exp(-0.5 * t2 * t2)
        return val

    @staticmethod
    def zFit_1931(wave, debug=False):
        t1 = (wave - 437.0) * (0.0845 if wave < 437.0 else 0.0278)
        t2 = (wave - 459.0) * (0.0385 if wave < 459.0 else 0.0725)
        val = 1.217 * math.exp(-0.5 * t1 * t1) + 0.681 * math.exp(-0.5 * t2 * t2)
        return val

    def get_RGB(self, wavelengths, reflectances):
        """
        Convert a spectral distribution to sRGB.
        Wavelengths less than 100 are assumed to be in meters and are converted to nm.
        Reflectances are normalized so that they sum to 1.
        Returns normalized sRGB values in the range [0, 1] (np.float32).
        
        :param wavelengths: List of wavelengths (in nm or meters).
        :param reflectances: List of reflectance intensity values.
        :return: np.array of [R, G, B] in [0, 1] (np.float32).
        """
        # Convert wavelengths to nm if they appear to be in meters.
        wavelengths_nm = [w * 1e9 if w < 100 else w for w in wavelengths]
        # Normalize reflectances so that their sum equals 1.
        total_refl = sum(reflectances)
        if total_refl > 0:
            reflectances_norm = [r / total_refl for r in reflectances]
        else:
            reflectances_norm = reflectances
        # Integrate using the normalized reflectances.
        total_x = 0.0
        total_y = 0.0
        total_z = 0.0
        for nm, refl in zip(wavelengths_nm, reflectances_norm):
            total_x += self.xFit_1931(nm, self.debug) * refl
            total_y += self.yFit_1931(nm, self.debug) * refl
            total_z += self.zFit_1931(nm, self.debug) * refl
        total_xyz = [total_x, total_y, total_z]
        rgb = self.XYZ_to_sRGB(total_xyz, self.step_size, self.debug)
        return rgb

def convert_csv_spectral_to_rgb(input_csv, output_csv, step_size=1):
    """
    Read a spectral BSDF/BCSDF CSV, group rows by the four angular parameters
    (theta_i, phi_i, theta_r, phi_r), convert each spectral distribution
    (wavelengths assumed to be in nm) to sRGB, and write the RGB output
    to a new CSV. The output sRGB values are normalized to [0, 1] as np.float32.
    
    Expected CSV columns: "wl", "theta_i", "phi_i", "theta_r", "phi_r", "intensity_real"
    """
    df = pd.read_csv(input_csv)
    if "intensity_real" in df.columns:
        intensity_col = "intensity_real"
    elif "intensity" in df.columns:
        intensity_col = "intensity"
    else:
        raise ValueError("Input CSV must contain either 'intensity_real' or 'intensity' column.")
    required_cols = ["wl", "theta_i", "phi_i", "theta_r", "phi_r", intensity_col]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Input CSV must contain these columns: {required_cols}")

    grouped = df.groupby(["theta_i", "phi_i", "theta_r", "phi_r"])
    converter = SpectralToRGBConverter(step_size=step_size, debug=True)
    output_rows = []
    for (theta_i, phi_i, theta_r, phi_r), group in grouped:
        wavelengths = group["wl"].tolist()
        intensities = group[intensity_col].tolist()
        rgb = converter.get_RGB(wavelengths, intensities)
        output_rows.append({
            "theta_i": theta_i,
            "phi_i": phi_i,
            "theta_r": theta_r,
            "phi_r": phi_r,
            "R": rgb[0],
            "G": rgb[1],
            "B": rgb[2]
        })
    result_df = pd.DataFrame(output_rows)
    result_df.to_csv(output_csv, index=False)
    print(f"DEBUG: Saved RGB results to {output_csv}")
    return result_df
if __name__ == "__main__":
    # For testing purposes, create a dummy CSV with spectral data.
    input_csv = "dummy_spectral.csv"
    output_csv = "dummy_rgb.csv"
    
    # Create dummy spectral data with wavelengths in nm.
    data = {
        "wl": [700, 666.67, 633.33, 600, 566.67, 533.33, 500, 466.67, 433.33, 400],
        "theta_i": [0] * 10,
        "phi_i": [0] * 10,
        "theta_r": [30] * 10,
        "phi_r": [90] * 10,
        "intensity_real": [0.053937, 0.244243, 0.154499, 0.017187, 0.030292, 0.036305, 0.051661, 0.013430, 0.038748, 0.052562]
    }
    dummy_df = pd.DataFrame(data)
    dummy_df.to_csv(input_csv, index=False)
    convert_csv_spectral_to_rgb(input_csv, output_csv, step_size=33.33)
