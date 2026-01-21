import json
from pathlib import Path

def find_completed_distributions(manifest_path):
    """
    Recursively finds all distributions marked as "complete" in the manifest.
    """
    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
        
    completed_paths = []

    def recurse_manifest(data, current_path):
        for key, value in data.items():
            new_path = current_path / key
            if isinstance(value, dict):
                recurse_manifest(value, new_path)
            elif value == "complete":
                if new_path.exists():
                    completed_paths.append(new_path)
                else:
                    print(f"Warning: Path does not exist for completed entry: {new_path}")

    recurse_manifest(manifest, base_dir)
    return completed_paths

if __name__ == "__main__":
    manifest_file = 'c:/Users/Joel/Dropbox/Code/Wave Based Multi Scale Materials/sim_io/shape_distributions/yarn_distribution/simulation_manifest.json'
    
    print(f"Searching for completed distributions based on:\n{manifest_file}\n")
    
    completed = find_completed_distributions(manifest_file)
    
    if completed:
        print("Found completed distributions:")
        for path in completed:
            print(f"- {path}")
    else:
        print("No completed distributions found.")
