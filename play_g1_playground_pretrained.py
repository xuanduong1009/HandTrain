import os
import runpy

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def main() -> None:
    script_path = os.path.join(os.path.dirname(__file__), "core", "play_g1_playground_pretrained.py")
    runpy.run_path(script_path, run_name="__main__")


if __name__ == "__main__":
    main()
