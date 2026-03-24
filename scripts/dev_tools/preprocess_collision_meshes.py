import argparse
from pathlib import Path


def _load_dependencies():
    try:
        import coacd  # type: ignore
    except ImportError as exc:
        raise SystemExit("Missing dependency: coacd. Install with `pip install coacd`.") from exc
    try:
        import trimesh  # type: ignore
    except ImportError as exc:
        raise SystemExit("Missing dependency: trimesh. Install with `pip install trimesh`.") from exc
    return coacd, trimesh


def export_parts(parts, output_dir: Path, stem: str, trimesh_module) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    for index, part in enumerate(parts):
        mesh = trimesh_module.Trimesh(vertices=part[0], faces=part[1], process=False)
        out_path = output_dir / f"{stem}_col_{index}.obj"
        mesh.export(out_path)
        exported.append(out_path)
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate convex collision hulls for MuJoCo assets using CoACD.")
    parser.add_argument("-i", "--input", required=True, help="Input OBJ/STL mesh path.")
    parser.add_argument("-o", "--output-dir", required=True, help="Directory to write hull OBJ files.")
    parser.add_argument("-t", "--threshold", type=float, default=0.05, help="CoACD approximation threshold.")
    parser.add_argument("--preprocess-mode", default="auto", choices=["auto", "on", "off"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coacd, trimesh_module = _load_dependencies()

    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    mesh = trimesh_module.load(input_path, force="mesh")
    if not isinstance(mesh, trimesh_module.Trimesh):
        raise TypeError(f"Expected a single mesh, got {type(mesh)} from {input_path}")

    coacd_mesh = coacd.Mesh(mesh.vertices, mesh.faces)
    parts = coacd.run_coacd(
        coacd_mesh,
        threshold=float(args.threshold),
        preprocess_mode=str(args.preprocess_mode),
    )

    exported = export_parts(parts, output_dir, input_path.stem, trimesh_module)
    print("Exported collision hulls:")
    for path in exported:
        print(path)


if __name__ == "__main__":
    main()
