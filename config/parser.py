import json
import argparse


def load_config(json_file):
    with open(json_file, "r") as f:
        return json.load(f)


def parse_config():
    # First, get the --config argument only
    config_parser = argparse.ArgumentParser()
    config_parser.add_argument(
        "--config", type=str, required=True, help="Path to the config JSON file"
    )
    config_args, remaining_argv = config_parser.parse_known_args()

    # Load config file
    config = load_config(config_args.config)

    # Now, define full parser with defaults from config
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, default=config_args.config
    )  # keep it for completeness
    parser.add_argument("--root", type=str, default=config["root"])
    parser.add_argument("--width", type=int, default=config["width"])
    parser.add_argument("--steps", type=int, default=config["steps"])
    parser.add_argument("--validate_freq", type=int, default=config["validate_freq"])
    parser.add_argument("--device", type=str, default=config["device"])

    parser.add_argument("--experiment", type=str, default=config["experiment"])
    parser.add_argument("--resume_epoch", type=int, default=config["resume_epoch"])

    args = parser.parse_args(remaining_argv)
    return args
