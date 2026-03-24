import os
import runpy


def main() -> None:
    script_path = os.path.join(os.path.dirname(__file__), "core", "custom_env_realism_test.py")
    runpy.run_path(script_path, run_name="__main__")


if __name__ == "__main__":
    main()
