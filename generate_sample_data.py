"""
generate_sample_data.py
=======================
Creates a variety of sample VTK datasets so you can test the pipeline
without real simulation data.  Requires the ``vtk`` package.

Install:  pip install vtk
Run:      python generate_sample_data.py [--output-dir data] [--resolution 20]
           python generate_sample_data.py --all          # generate every dataset
           python generate_sample_data.py --list         # list available generators

Datasets created
----------------
1. sphere_volume.vtp      – Poly surface with Pressure + Velocity fields
2. heat_volume.vtr        – Rectilinear grid with Temperature (heat-diffusion)
3. timestep_NNNN.vtp      – Animated pulsing sphere (time-series)
4. turbulence_NNNN.vts    – 3-D structured grid turbulence field (NEW)
5. collection.pvd          – PVD collection pointing to all time-series files (NEW)
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

try:
    import vtk
except ImportError:
    print("vtk not found. Install with:  pip install vtk")
    raise


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_float_array(name: str, values, n_components: int = 1) -> vtk.vtkFloatArray:
    """Convenience: create a vtkFloatArray from *values* (flat sequence)."""
    arr = vtk.vtkFloatArray()
    arr.SetName(name)
    arr.SetNumberOfComponents(n_components)
    if n_components == 1:
        for v in values:
            arr.InsertNextValue(v)
    else:
        for tup in values:
            arr.InsertNextTuple(tup)
    return arr


def _save_polydata(pd: vtk.vtkPolyData, path: str):
    w = vtk.vtkXMLPolyDataWriter()
    w.SetFileName(path)
    w.SetInputData(pd)
    w.Write()


def _save_rectilinear(grid: vtk.vtkRectilinearGrid, path: str):
    w = vtk.vtkXMLRectilinearGridWriter()
    w.SetFileName(path)
    w.SetInputData(grid)
    w.Write()


def _save_structured(grid: vtk.vtkStructuredGrid, path: str):
    w = vtk.vtkXMLStructuredGridWriter()
    w.SetFileName(path)
    w.SetInputData(grid)
    w.Write()


# ── 1. Sphere VTP ─────────────────────────────────────────────────────────────

def make_sphere_vtp(output_dir: str = "data", filename: str = "sphere_volume.vtp",
                    resolution: int = 20) -> str:
    """Volumetric sphere poly-mesh with Pressure and Velocity point arrays."""
    sphere = vtk.vtkSphereSource()
    sphere.SetThetaResolution(resolution)
    sphere.SetPhiResolution(resolution)
    sphere.SetRadius(1.0)
    sphere.Update()
    pd = sphere.GetOutput()

    pts = pd.GetPoints()
    n   = pts.GetNumberOfPoints()

    pressure = _make_float_array(
        "Pressure",
        (math.exp(-(sum(c**2 for c in pts.GetPoint(i)))) for i in range(n)),
    )
    velocity = _make_float_array(
        "Velocity",
        ((-pts.GetPoint(i)[1], pts.GetPoint(i)[0], 0.1 * pts.GetPoint(i)[2])
         for i in range(n)),
        n_components=3,
    )
    # Turbulent kinetic energy (scalar per point)
    tke = _make_float_array(
        "TKE",
        (0.5 * sum(v**2 for v in (-pts.GetPoint(i)[1], pts.GetPoint(i)[0],
                                   0.1 * pts.GetPoint(i)[2]))
         for i in range(n)),
    )

    pd.GetPointData().AddArray(pressure)
    pd.GetPointData().AddArray(velocity)
    pd.GetPointData().AddArray(tke)
    pd.GetPointData().SetActiveVectors("Velocity")
    pd.GetPointData().SetActiveScalars("Pressure")

    path = os.path.join(output_dir, filename)
    _save_polydata(pd, path)
    print(f"  ✓ Saved: {path}  ({n} points)")
    return path


# ── 2. Rectilinear Grid (VTR) ─────────────────────────────────────────────────

def make_heat_vtr(output_dir: str = "data", filename: str = "heat_volume.vtr",
                  nx: int = 30, ny: int = 30, nz: int = 30) -> str:
    """3-D heat-diffusion scalar field on a rectilinear grid."""
    grid = vtk.vtkRectilinearGrid()
    grid.SetDimensions(nx, ny, nz)

    def _coords(n: int, lo: float = -1.0, hi: float = 1.0) -> vtk.vtkFloatArray:
        arr = vtk.vtkFloatArray()
        for i in range(n):
            arr.InsertNextValue(lo + (hi - lo) * i / max(n - 1, 1))
        return arr

    grid.SetXCoordinates(_coords(nx))
    grid.SetYCoordinates(_coords(ny))
    grid.SetZCoordinates(_coords(nz))

    temperature_vals = []
    for k in range(nz):
        z = -1.0 + 2.0 * k / (nz - 1)
        for j in range(ny):
            y = -1.0 + 2.0 * j / (ny - 1)
            for i in range(nx):
                x = -1.0 + 2.0 * i / (nx - 1)
                temperature_vals.append(
                    math.exp(-(x**2 + y**2 + z**2)) * math.cos(2 * math.pi * x)
                )

    grid.GetPointData().SetScalars(
        _make_float_array("Temperature", temperature_vals)
    )

    path = os.path.join(output_dir, filename)
    _save_rectilinear(grid, path)
    print(f"  ✓ Saved: {path}  ({nx}×{ny}×{nz} grid)")
    return path


# ── 3. Time-series VTP ────────────────────────────────────────────────────────

def make_time_series_vtp(output_dir: str = "data", basename: str = "timestep",
                          n_steps: int = 5, resolution: int = 15) -> list[str]:
    """Pulsing sphere animation: each time step is a separate VTP file."""
    paths = []
    for t in range(n_steps):
        radius = 0.5 + 0.5 * math.sin(2 * math.pi * t / n_steps)
        src = vtk.vtkSphereSource()
        src.SetRadius(radius)
        src.SetThetaResolution(resolution)
        src.SetPhiResolution(resolution)
        src.Update()
        pd = src.GetOutput()
        n  = pd.GetNumberOfPoints()

        # Per-step scalar (radius) and derived velocity
        radius_arr = _make_float_array("Radius", [radius] * n)
        phase      = 2 * math.pi * t / n_steps
        pts        = pd.GetPoints()
        velocity   = _make_float_array(
            "Velocity",
            ((-pts.GetPoint(i)[1] * math.cos(phase),
               pts.GetPoint(i)[0] * math.sin(phase),
               0.2 * pts.GetPoint(i)[2])
             for i in range(n)),
            n_components=3,
        )

        pd.GetPointData().SetScalars(radius_arr)
        pd.GetPointData().AddArray(velocity)

        path = os.path.join(output_dir, f"{basename}_{t:04d}.vtp")
        _save_polydata(pd, path)
        paths.append(path)
        print(f"  ✓ Saved: {path}  (r={radius:.3f})")

    return paths


# ── 4. Turbulence Structured Grid (VTS)  [NEW] ───────────────────────────────

def make_turbulence_vts(output_dir: str = "data", basename: str = "turbulence",
                         nx: int = 20, ny: int = 20, nz: int = 20,
                         n_steps: int = 4, seed: int = 42) -> list[str]:
    """
    4-D structured grid turbulence field (3-D snapshots over time).

    Generates nx×ny×nz structured grids with:
    - ``Velocity``   – 3-component field based on a sine/noise model
    - ``Pressure``   – scalar derived from velocity divergence approximation
    - ``Vorticity``  – curl magnitude (approximated analytically)
    """
    rng   = random.Random(seed)
    paths = []

    for t in range(n_steps):
        phase = 2 * math.pi * t / max(n_steps - 1, 1)
        grid  = vtk.vtkStructuredGrid()
        grid.SetDimensions(nx, ny, nz)

        pts_vtk = vtk.vtkPoints()
        pts_vtk.SetNumberOfPoints(nx * ny * nz)

        velocity_vals  = []
        pressure_vals  = []
        vorticity_vals = []

        idx = 0
        for k in range(nz):
            z = -1.0 + 2.0 * k / max(nz - 1, 1)
            for j in range(ny):
                y = -1.0 + 2.0 * j / max(ny - 1, 1)
                for i in range(nx):
                    x = -1.0 + 2.0 * i / max(nx - 1, 1)
                    pts_vtk.SetPoint(idx, x, y, z)

                    # Velocity: sinusoidal base + small random perturbation
                    noise = rng.gauss(0, 0.05)
                    vx = math.sin(math.pi * x + phase) * math.cos(math.pi * y) + noise
                    vy = -math.cos(math.pi * x) * math.sin(math.pi * y + phase) + noise
                    vz = 0.3 * math.sin(math.pi * z + phase) + noise * 0.5
                    velocity_vals.append((vx, vy, vz))

                    # Pressure: Bernoulli-like (kinetic energy proxy)
                    pressure_vals.append(1.0 - 0.5 * (vx**2 + vy**2 + vz**2))

                    # Vorticity magnitude (∂vy/∂x − ∂vx/∂y approximation)
                    dvydx = math.pi * math.sin(math.pi * x) * math.sin(math.pi * y + phase)
                    dvxdy = math.pi * math.sin(math.pi * x + phase) * math.sin(math.pi * y)
                    vorticity_vals.append(abs(dvydx - dvxdy))

                    idx += 1

        grid.SetPoints(pts_vtk)
        grid.GetPointData().AddArray(
            _make_float_array("Velocity", velocity_vals, n_components=3)
        )
        grid.GetPointData().SetScalars(
            _make_float_array("Pressure", pressure_vals)
        )
        grid.GetPointData().AddArray(
            _make_float_array("Vorticity", vorticity_vals)
        )
        grid.GetPointData().SetActiveVectors("Velocity")

        path = os.path.join(output_dir, f"{basename}_{t:04d}.vts")
        _save_structured(grid, path)
        paths.append(path)
        print(f"  ✓ Saved: {path}  (t={t}, phase={phase:.2f} rad)")

    return paths


# ── 5. PVD Collection File  [NEW] ────────────────────────────────────────────

def make_pvd_collection(output_dir: str = "data", pvd_name: str = "collection.pvd",
                         file_paths: list[str] | None = None,
                         timestep_delta: float = 0.1) -> str:
    """
    Write a ParaView Data (PVD) XML collection file that references a list of
    VTK dataset files as an ordered time series.

    Parameters
    ----------
    file_paths : list of absolute or relative paths to include
    timestep_delta : physical time increment between consecutive files
    """
    if file_paths is None:
        file_paths = []

    pvd_path = os.path.join(output_dir, pvd_name)
    # Make paths relative to pvd file location for portability
    pvd_dir  = Path(output_dir).resolve()

    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
             '  <Collection>']

    for i, fp in enumerate(file_paths):
        try:
            rel = Path(fp).resolve().relative_to(pvd_dir)
        except ValueError:
            rel = Path(fp)
        t = i * timestep_delta
        lines.append(f'    <DataSet timestep="{t:.4f}" group="" part="0" file="{rel}"/>')

    lines += ['  </Collection>', '</VTKFile>']

    with open(pvd_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"  ✓ Saved: {pvd_path}  ({len(file_paths)} entries)")
    return pvd_path


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate sample VTK datasets for pipeline testing.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_sample_data.py
  python generate_sample_data.py --output-dir /tmp/vtk_data --resolution 30
  python generate_sample_data.py --only sphere heat
  python generate_sample_data.py --list
        """,
    )
    p.add_argument("--output-dir", default="data",
                   help="Directory to write datasets into (default: data/)")
    p.add_argument("--resolution", type=int, default=20,
                   help="Sphere/grid resolution (default: 20)")
    p.add_argument("--steps", type=int, default=5,
                   help="Number of time-series steps (default: 5)")
    p.add_argument("--only", nargs="+",
                   choices=["sphere", "heat", "timeseries", "turbulence"],
                   metavar="NAME",
                   help="Only generate specific datasets")
    p.add_argument("--list", action="store_true",
                   help="List available dataset names and exit")
    return p


GENERATORS = {
    "sphere":      "make_sphere_vtp      – poly sphere with Pressure/Velocity/TKE",
    "heat":        "make_heat_vtr        – rectilinear grid Temperature field",
    "timeseries":  "make_time_series_vtp – pulsing sphere VTP time series + PVD",
    "turbulence":  "make_turbulence_vts  – 4-D structured grid turbulence field + PVD",
}


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.list:
        print("Available generators:")
        for name, desc in GENERATORS.items():
            print(f"  {desc}")
        sys.exit(0)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    only = set(args.only) if args.only else set(GENERATORS.keys())

    t0 = time.perf_counter()
    print(f"Generating sample VTK datasets → {output_dir}/\n")

    all_series_paths: list[str] = []

    if "sphere" in only:
        print("[1/4] Sphere poly-mesh …")
        make_sphere_vtp(output_dir, resolution=args.resolution)

    if "heat" in only:
        print("[2/4] Heat rectilinear grid …")
        make_heat_vtr(output_dir, nx=args.resolution, ny=args.resolution, nz=args.resolution)

    if "timeseries" in only:
        print("[3/4] Pulsing sphere time-series …")
        ts_paths = make_time_series_vtp(output_dir, n_steps=args.steps,
                                         resolution=args.resolution)
        pvd = make_pvd_collection(output_dir, "timestep_series.pvd", ts_paths)
        all_series_paths.extend(ts_paths)

    if "turbulence" in only:
        print("[4/4] Turbulence structured grid …")
        turb_paths = make_turbulence_vts(output_dir, n_steps=args.steps,
                                          nx=args.resolution, ny=args.resolution,
                                          nz=args.resolution)
        pvd = make_pvd_collection(output_dir, "turbulence_series.pvd", turb_paths)
        all_series_paths.extend(turb_paths)

    elapsed = time.perf_counter() - t0
    print(f"\n✅ Done in {elapsed:.2f}s — files are in '{output_dir}/'")
    print("   Point pipeline_config.yaml at these files to render them.")


if __name__ == "__main__":
    main()
