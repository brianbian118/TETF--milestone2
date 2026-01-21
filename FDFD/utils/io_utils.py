# utils/io_utils.py

import os
import json
import numpy as np # Ensure numpy is imported

def mkdir_if_needed(path):
    """Create that directory if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)

class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types and DotDict objects. """
    def default(self, obj):
        # This encoder now serves as a final fallback. 
        # _deep_convert_numpy_types should handle most cases.
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.complexfloating): # Handle complex numbers
            return str(obj) # Convert complex to string "(real+imagj)"
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_): # Handle numpy bool
            return bool(obj)
        elif callable(obj):
             return obj.__name__
        # Handle DotDict or any object with to_dict method
        elif hasattr(obj, 'to_dict') and callable(obj.to_dict):
            return _deep_convert_numpy_types(obj.to_dict())
        # Handle objects with __dict__ (generic object serialization)
        elif hasattr(obj, '__dict__'):
            return _deep_convert_numpy_types(vars(obj))
        return super().default(obj)

DEBUG_DEEP_CONVERT = False # Set to False to disable diagnostic prints

def _deep_convert_numpy_types(obj): # Removed 'path' parameter
    """
    Recursively traverses a dictionary or list and converts NumPy types
    to native Python types. Also handles callables by converting to name.
    Diagnostic prints are active if DEBUG_DEEP_CONVERT is True.
    """
    # if DEBUG_DEEP_CONVERT:
    #     # The 'path' variable would be undefined here if we remove it from the signature
    #     # For true path tracing, it would need to be passed down.
    #     # print(f"[CONVERT_TRACE] Current Path: {path}, Type: {type(obj)}, Value (partial): {str(obj)[:100]}")
    #     pass


    if isinstance(obj, dict):
        new_dict = {}
        for k, v in obj.items():
            # Recursive call without path_trace
            new_dict[k] = _deep_convert_numpy_types(v) 
        return new_dict
    # Handle DotDict or any object with to_dict method (before list check)
    elif hasattr(obj, 'to_dict') and callable(obj.to_dict):
        return _deep_convert_numpy_types(obj.to_dict())
    elif isinstance(obj, list):
        new_list = []
        for i, v in enumerate(obj):
            # Recursive call without path_trace
            new_list.append(_deep_convert_numpy_types(v))
        return new_list
    elif isinstance(obj, np.integer):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting np.integer {obj} (type: {type(obj)}) to int")
        #     pass
        return int(obj)
    elif isinstance(obj, np.floating):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting np.floating {obj} (type: {type(obj)}) to float")
        #     pass
        return float(obj)
    elif isinstance(obj, np.complexfloating):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting np.complexfloating {obj} (type: {type(obj)}) to str")
        #     pass
        return str(obj) # Convert complex to string for JSON
    elif isinstance(obj, np.ndarray):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting np.ndarray to list")
        #     pass
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting np.bool_ {obj} (type: {type(obj)}) to bool")
        #     pass
        return bool(obj)
    elif callable(obj):
        # if DEBUG_DEEP_CONVERT:
        #     # print(f"[CONVERT_TRACE] Path: {path}, Converting callable {obj.__name__} to str")
        #     pass
        return obj.__name__
    # else:
    #     if DEBUG_DEEP_CONVERT and isinstance(obj, (np.generic, np.ndarray)):
    #         # print(f"[CONVERT_TRACE] Path: {path}, WARNING: Potentially unhandled NumPy type: {type(obj)}, Value: {obj}")
    #         pass
    return obj

def save_json_config(config_obj, file_path):
    """
    Safely dump (most of) sim_config into JSON so we can always recover
    what parameters were used. Uses a custom encoder for NumPy types
    and a pre-emptive deep conversion with diagnostics.
    """
    dict_to_save = None
    if hasattr(config_obj, 'to_dict') and callable(config_obj.to_dict):
        dict_to_save = config_obj.to_dict()
    elif isinstance(config_obj, dict):
        dict_to_save = config_obj
    else:
        raise TypeError("config_obj must be a dictionary or have a to_dict() method.")
    
    # if DEBUG_DEEP_CONVERT:
    #     print("[SAVE_JSON_CONFIG] Starting deep conversion with diagnostics...")
    
    fully_converted_dict = _deep_convert_numpy_types(dict_to_save) # Initial call, no path

    # if DEBUG_DEEP_CONVERT:
    #     print("[SAVE_JSON_CONFIG] Deep conversion finished. Attempting JSON dump...")

    try:
        with open(file_path, "w") as f:
            json.dump(fully_converted_dict, f, indent=2, cls=NumpyEncoder)
        # if DEBUG_DEEP_CONVERT: # Only print if debugging was on
        #     print("[SAVE_JSON_CONFIG] JSON dump successful.")
    except TypeError as e:
        print(f"*** ERROR in save_json_config during json.dump: {e!r}")
        print(f"    Problematic dictionary (partial, up to 5 top-level keys and their types/values):")
        count = 0
        for k, v in fully_converted_dict.items():
            print(f"    Key: '{k}', Type: {type(v)}, Value (partial): {str(v)[:200]}")
            count +=1
            if count >=5:
                break
        raise # Re-raise the error after printing debug info

def create_sub_dir(sim_config_obj): # Renamed for clarity
    """
    Construct a unique "group" folder name from sim_config_obj, create that directory
    under whatever is currently in sim_config_obj.paths.save_dir, update
    sim_config_obj.paths.save_dir to point at the new sub‐folder, and return
    just the folder's name (not the full path).
    """
    # 1) Extract shape‐type, n_real, n_imag using attribute access
    shape_type = sim_config_obj.shape.shape_type
    n_real     = sim_config_obj.simulation.n_real
    n_imag     = sim_config_obj.simulation.n_imag

    # 2) Extract lists of incident parameters using attribute access
    wls_list   = sim_config_obj.incident.wavelengths_nm
    theta_list = sim_config_obj.incident.theta_i
    phi_list   = sim_config_obj.incident.phi_i
    pol_list   = sim_config_obj.incident.pol_angles_deg
    phase_list = sim_config_obj.incident.phase_angles_deg

    # 3) Join each list into a "-"‐delimited string
    wls_str   = "-".join(f"{wl}"   for wl   in wls_list)
    theta_str = "-".join(f"{t}"    for t    in theta_list)
    phi_str   = "-".join(f"{p}"    for p    in phi_list)
    pol_str   = "-".join(f"{p}"    for p    in pol_list)
    phase_str = "-".join(f"{ph}"   for ph   in phase_list)

    # 4) Build the group folder name
    name = (
        f"shape={shape_type}_nr={n_real:.2f}_ni={n_imag:.3f}_"
        f"wl=[{wls_str}]_θ=[{theta_str}]_φ=[{phi_str}]_pol=[{pol_str}]_phase=[{phase_str}]"
    )

    # 5) Use whatever top‐level directory is already in sim_config_obj.paths.save_dir
    base_dir = str(sim_config_obj.paths.save_dir) # Ensure it's a string
    group_dir = os.path.join(base_dir, name)
    mkdir_if_needed(group_dir)

    # 6) Overwrite sim_config_obj.paths.save_dir so all future writes go here
    sim_config_obj.paths.save_dir = group_dir

    # 7) Return just the folder's name (caller can inspect sim_config_obj.paths.save_dir for full path)
    return name
