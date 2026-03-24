import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from core.test_robot_camera_viewer import main


if __name__ == "__main__":
    main()
