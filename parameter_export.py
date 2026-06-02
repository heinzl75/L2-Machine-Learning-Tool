import json
import os
from datetime import datetime


def _to_json_serializable(value):
    if isinstance(value, dict):
        return {k: _to_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_serializable(v) for v in value]
    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        try:
            return _to_json_serializable(value.tolist())
        except Exception:
            pass
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            pass
    return value


def export_model_parameters(model, metrics, filepath=None, additional_info=None):
    """
    Export model parameters, metrics, and configuration to a JSON file.

    Parameters:
    - model: Trained Hilomot model
    - metrics: Dictionary with performance metrics
    - filepath: Path to save the file (optional, auto-generated if None)
    - additional_info: Dictionary with additional metadata

    Returns:
    - filepath: Path where the file was saved
    """
    if filepath is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"model_parameters_{timestamp}.json"

    # Extract model configuration and real learned parameters
    if hasattr(model, 'to_dict'):
        model_data = model.to_dict()
    else:
        model_data = {
            "max_leafs": getattr(model, 'max_leafs', None),
            "min_samples_per_leaf": getattr(model, 'min_samples_per_leaf', None),
            "smoothness": float(getattr(model, 'smoothness', 0)),
            "demanded_membership_value": float(getattr(model, 'demanded_membership_value', 0)),
            "oblique": getattr(model, 'oblique', None),
            "input_min": getattr(model, 'input_min', None).tolist() if getattr(model, 'input_min', None) is not None else None,
            "input_scale": getattr(model, 'input_scale', None).tolist() if getattr(model, 'input_scale', None) is not None else None,
            "output_min": getattr(model, 'output_min', None).tolist() if getattr(model, 'output_min', None) is not None else None,
            "output_scale": getattr(model, 'output_scale', None).tolist() if getattr(model, 'output_scale', None) is not None else None,
        }

    config = {
        "model_type": "HilomotRegressor",
        "model": model_data,
        "scaling": {
            "input_min": model_data.get('input_min'),
            "input_scale": model_data.get('input_scale'),
            "output_min": model_data.get('output_min'),
            "output_scale": model_data.get('output_scale')
        },
        "performance_metrics": {
            "mse": float(metrics.get('mse', 0)),
            "mae": float(metrics.get('mae', 0)),
            "correlation": float(metrics.get('correlation', 0)),
            "r_squared": float(metrics.get('r_squared', 0)),
            "n_leaves": int(metrics.get('n_leaves', 0))
        },
        "metadata": {
            "export_timestamp": datetime.now().isoformat(),
            "data_shape": getattr(model, 'n_features', None),
            "output_dimensions": getattr(model, 'n_outputs', None)
        }
    }

    # Add additional info if provided
    if additional_info:
        config["metadata"].update(additional_info)

    # Convert any NumPy arrays / scalars in the config into JSON-serializable objects
    serializable_config = _to_json_serializable(config)

    # Save to JSON file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(serializable_config, f, indent=2, ensure_ascii=False)

    print(f"Model parameters exported to: {filepath}")
    return filepath


def import_model_parameters(filepath):
    """
    Import model parameters from a JSON file.

    Parameters:
    - filepath: Path to the JSON file

    Returns:
    - config: Dictionary with model configuration
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        config = json.load(f)

    return config


def create_model_from_config(config):
    """
    Create a Hilomot model instance from imported configuration.

    Parameters:
    - config: Configuration dictionary from import_model_parameters()

    Returns:
    - model: Hilomot model instance (not trained)
    """
    from hilomot import Hilomot

    params = config["parameters"]
    model = Hilomot(
        max_leafs=params["max_leafs"],
        min_samples_per_leaf=params["min_samples_per_leaf"],
        smoothness=params["smoothness"],
        demanded_membership_value=params["demanded_membership_value"],
        oblique=params["oblique"]
    )

    # Restore scaling parameters if available
    scaling = config.get("scaling", {})
    if scaling.get("input_min") is not None:
        model.input_min = np.array(scaling["input_min"])
        model.input_scale = np.array(scaling["input_scale"])
        model.output_min = np.array(scaling["output_min"])
        model.output_scale = np.array(scaling["output_scale"])
        model.n_features = len(model.input_min)
        model.n_outputs = len(model.output_min)

    return model


def export_parameters_to_text(config, filepath=None):
    """
    Export parameters in a human-readable text format.

    Parameters:
    - config: Configuration dictionary
    - filepath: Output file path (optional)
    """
    if filepath is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"model_parameters_{timestamp}.txt"

    lines = []
    lines.append("=" * 60)
    lines.append("LMNTOOL MODEL PARAMETERS EXPORT")
    lines.append("=" * 60)
    lines.append("")

    # Model type and basic info
    lines.append("MODEL CONFIGURATION")
    lines.append("-" * 30)
    lines.append(f"Model Type: {config['model_type']}")
    lines.append(f"Export Time: {config['metadata']['export_timestamp']}")
    lines.append("")

    # Parameters
    lines.append("MODEL PARAMETERS")
    lines.append("-" * 30)
    model_data = config.get('model', {})
    params = model_data.get('parameters', {}) if isinstance(model_data, dict) else {}
    if params:
        for key, value in params.items():
            lines.append(f"{key}: {value}")
    else:
        # Fall back to top-level model fields
        for key in ['max_leafs', 'min_samples_per_leaf', 'smoothness', 'demanded_membership_value', 'oblique']:
            if key in model_data:
                lines.append(f"{key}: {model_data[key]}")
    lines.append("")

    # Tree structure and learned model parameters
    lines.append("MODEL TREE")
    lines.append("-" * 30)

    def dump_node(node, indent=0):
        prefix = ' ' * indent
        lines.append(f"{prefix}Node: {node.get('name', 'unknown')}")
        lines.append(f"{prefix}  is_leaf: {node.get('is_leaf', True)}")
        if node.get('w') is not None:
            lines.append(f"{prefix}  w: {node['w']}")
        if node.get('kappa') is not None:
            lines.append(f"{prefix}  kappa: {node['kappa']}")
        if node.get('center') is not None:
            lines.append(f"{prefix}  center: {node['center']}")
        if node.get('parameter') is not None:
            lines.append(f"{prefix}  parameter: {node['parameter'].tolist() if hasattr(node['parameter'], 'tolist') else node['parameter']}")
        if node.get('left') is not None:
            dump_node(node['left'], indent + 2)
        if node.get('right') is not None:
            dump_node(node['right'], indent + 2)

    tree = model_data.get('tree') if isinstance(model_data, dict) else None
    if tree:
        tree['name'] = tree.get('name', 'root')
        tree['is_leaf'] = tree.get('left') is None and tree.get('right') is None
        dump_node(tree)
    else:
        lines.append("No tree structure available")
    lines.append("")

    # Performance metrics
    lines.append("PERFORMANCE METRICS")
    lines.append("-" * 30)
    metrics = config['performance_metrics']
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"{key.upper()}: {value:.6f}")
        else:
            lines.append(f"{key.upper()}: {value}")
    lines.append("")

    # Scaling information
    lines.append("SCALING PARAMETERS")
    lines.append("-" * 30)
    scaling = config['scaling']
    if scaling.get('input_min') is not None:
        lines.append("Input Scaling:")
        lines.append(f"  Min: {scaling['input_min']}")
        lines.append(f"  Scale: {scaling['input_scale']}")
        lines.append("Output Scaling:")
        lines.append(f"  Min: {scaling['output_min']}")
        lines.append(f"  Scale: {scaling['output_scale']}")
    else:
        lines.append("No scaling information available")
    lines.append("")

    # Metadata
    lines.append("METADATA")
    lines.append("-" * 30)
    meta = config['metadata']
    for key, value in meta.items():
        lines.append(f"{key}: {value}")

    lines.append("")
    lines.append("=" * 60)

    # Write to file
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f"Parameters exported to text file: {filepath}")
    return filepath


# Example usage functions
def save_model_snapshot(model, metrics, description=""):
    """
    Save a complete model snapshot with description.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = f"model_snapshot_{timestamp}.json"
    txt_file = f"model_snapshot_{timestamp}.txt"

    # Add description to metadata
    additional_info = {"description": description} if description else None

    # Export both formats
    export_model_parameters(model, metrics, json_file, additional_info)
    config = import_model_parameters(json_file)
    export_parameters_to_text(config, txt_file)

    return json_file, txt_file


def load_model_snapshot(json_filepath):
    """
    Load a complete model snapshot.
    """
    config = import_model_parameters(json_filepath)
    model = create_model_from_config(config)

    return model, config


# Integration with main.py
def add_export_functionality_to_main():
    """
    This function shows how to integrate the export functionality into main.py
    """
    # After model training and metrics calculation, add:

    # export_model_parameters(model, metrics)  # JSON format
    # config = import_model_parameters("model_parameters_20241201_120000.json")
    # export_parameters_to_text(config)  # Human-readable text format

    # For complete snapshots:
    # json_file, txt_file = save_model_snapshot(model, metrics, "Best model configuration")
    # loaded_model, loaded_config = load_model_snapshot(json_file)</content>


