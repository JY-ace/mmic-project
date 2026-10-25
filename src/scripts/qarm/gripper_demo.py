"""Open a Genesis viewer window and repeatedly open/close the community QArm.

Use --headless --cycles 2 to check the same control loop without a window.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from mmic_project.qarm_gripper import FINGER_JOINTS, gripper_targets, gripper_scalar_limits

ARM_JOINTS = ("YAW", "SHOULDER", "ELBOW", "WRIST")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--cycles", type=int, default=0, help="0 repeats until window close / Ctrl+C")
    parser.add_argument("--period", type=float, default=4.0, help="seconds for open -> closed -> open")
    parser.add_argument("--open", dest="open_grip", type=float, help="lower scalar endpoint; default: first joint limit")
    parser.add_argument("--closed", dest="closed_grip", type=float, help="upper scalar endpoint; default: first joint limit")
    parser.add_argument("--record", type=Path, help="save an MP4 of a close-up camera view")
    parser.add_argument("--fps", type=int, default=25, help="recording frame rate (1-100)")
    args = parser.parse_args()
    if args.cycles < 0 or not math.isfinite(args.period) or args.period <= 0:
        parser.error("--cycles must be >= 0 and --period must be finite and > 0")
    if args.headless and not args.cycles:
        parser.error("--headless requires a finite --cycles count")
    if args.record and not args.cycles:
        parser.error("--record requires a finite --cycles count")
    if not 1 <= args.fps <= 100:
        parser.error("--fps must be between 1 and 100")
    if args.record:
        args.record = args.record.resolve()
        if args.record.exists():
            parser.error(f"Refusing to overwrite recording: {args.record}")
        args.record.parent.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import genesis as gs

    urdf = ROOT / "assets/qarm-community/qarm_with_gripper.urdf"
    if not urdf.is_file():
        parser.error(f"Missing community model: {urdf}")
    # The legacy loader requires material names. Normalize a temporary copy so
    # hand-edited assets can retain their original formatting and geometry.
    render_tmp = tempfile.TemporaryDirectory(prefix="qarm-demo-")
    model = ET.parse(urdf)
    joint_limits = {j.attrib["name"]: (float(j.find("limit").attrib["lower"]),
                                     float(j.find("limit").attrib["upper"]))
                    for j in model.findall("joint") if j.attrib["name"] in FINGER_JOINTS}
    scalar_min, scalar_max = gripper_scalar_limits(joint_limits)
    args.open_grip = scalar_min if args.open_grip is None else args.open_grip
    args.closed_grip = scalar_max if args.closed_grip is None else args.closed_grip
    if not scalar_min <= args.open_grip < args.closed_grip <= scalar_max:
        parser.error(f"require {scalar_min} <= --open < --closed <= {scalar_max}")
    print(f"Scalar limits: [{scalar_min}, {scalar_max}]; targets at endpoints: "
          f"{gripper_targets(args.open_grip)} -> {gripper_targets(args.closed_grip)}", flush=True)
    for i, material in enumerate(model.findall(".//material")):
        if not material.get("name"):
            material.set("name", f"qarm_demo_material_{i}")
    for mesh in model.findall(".//mesh"):
        mesh.set("filename", str((urdf.parent / mesh.attrib["filename"]).resolve()))
    render_urdf = Path(render_tmp.name) / urdf.name
    model.write(render_urdf, encoding="utf-8", xml_declaration=True)
    dt = 0.01
    gs.init(backend=gs.cpu if args.backend == "cpu" else gs.gpu, logging_level="warning")
    try:
        scene = gs.Scene(
            # Recompute placeholder inertias; gravity remains off for inspection.
            sim_options=gs.options.SimOptions(dt=dt, substeps=4, gravity=(0, 0, 0)),
            rigid_options=gs.options.RigidOptions(
                enable_collision=True, enable_self_collision=True,
                enable_neutral_collision=True, enable_adjacent_collision=False),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.95, -0.65, 0.85), camera_lookat=(0.35, 0, 0.45),
                camera_fov=40, refresh_rate=60),
            show_viewer=not args.headless,
        )
        arm = scene.add_entity(gs.morphs.URDF(
            file=str(render_urdf), fixed=True, collision=True, recompute_inertia=True))
        camera = scene.add_camera(
            res=(960, 720), pos=(0.78, -0.36, 0.72), lookat=(0.43, 0, 0.49),
            fov=35, GUI=False) if args.record else None
        scene.build()
        arm_dofs = [arm.get_joint(name).dofs_idx_local[0] for name in ARM_JOINTS]
        finger_dofs = [arm.get_joint(name).dofs_idx_local[0] for name in FINGER_JOINTS]
        dofs = arm_dofs + finger_dofs
        # Upstream arm effort limits are zero. These caps are demo settings.
        caps = np.array([10.6, 21.2, 10.6, 4.1, 1.9, 1.9, 1.9, 1.9])
        arm.set_dofs_force_range(-caps, caps, dofs)
        # Requested numerical gains from Georgiaac3/qarm-rl routine1.py at
        # d13dfeb: used here as joint PD gains, not its Cartesian controller.
        arm.set_dofs_kp(np.array([200., 200., 200., 200., 2., 2., 2., 2.]), dofs)
        arm.set_dofs_kv(np.array([90., 90., 90., 90., 0.1, 0.1, 0.1, 0.1]), dofs)
        grip = args.open_grip
        arm.set_dofs_position(np.r_[np.zeros(4), gripper_targets(grip)], dofs)
        step, next_cycle = 0, 0
        low, high = np.full(4, np.inf), np.full(4, -np.inf)
        trace = []
        contact_pairs = set()
        deadline = time.perf_counter()
        if camera is not None:
            camera.start_recording(save_to_filename=str(args.record), fps=args.fps)
        print("One gripper scalar ->", ", ".join(FINGER_JOINTS), flush=True)
        print("Close the viewer or press Ctrl+C to stop.", flush=True)
        while args.cycles == 0 or step * dt < args.cycles * args.period:
            if not args.headless and not scene.viewer.is_alive():
                break
            t = step * dt
            # Dwell at both endpoints so targets actually touch their limits.
            phase = (t / args.period) % 1.0
            if phase < 0.15:
                blend = 0.0
            elif phase < 0.5:
                u = (phase - 0.15) / 0.35
                blend = 10*u**3 - 15*u**4 + 6*u**5
            elif phase < 0.65:
                blend = 1.0
            else:
                u = (phase - 0.65) / 0.35
                blend = 1.0 - (10*u**3 - 15*u**4 + 6*u**5)
            grip = args.open_grip + (args.closed_grip - args.open_grip) * blend
            arm.control_dofs_position(np.r_[np.zeros(4), gripper_targets(grip)], dofs)
            scene.step()
            q = arm.get_dofs_position(finger_dofs).cpu().numpy().reshape(-1)
            if not np.isfinite(q).all():
                raise RuntimeError(f"Non-finite finger state at step {step}: {q}")
            low, high = np.minimum(low, q), np.maximum(high, q)
            contacts = arm.get_contacts(with_entity=arm)
            n_contacts = len(contacts["link_a"])
            force = 0.0
            if n_contacts:
                force = float(contacts["force_a"].norm(dim=-1).max().item())
                for a, b in zip(contacts["link_a"].tolist(), contacts["link_b"].tolist()):
                    contact_pairs.add(tuple(sorted((scene.rigid_solver.links[a].name,
                                                    scene.rigid_solver.links[b].name))))
            trace.append((t, grip, q.copy(), n_contacts, force))
            if t >= next_cycle * args.period:
                print(f"cycle {next_cycle + 1}: grip={grip:.3f}, finger angles={q.round(3)}", flush=True)
                next_cycle += 1
            step += 1
            if not args.headless:
                deadline += dt
                time.sleep(max(0.0, deadline - time.perf_counter()))
        if camera is not None:
            camera.stop_recording()
            print(f"Saved recording to {args.record}", flush=True)
        summary = {"steps": step, "scalar_limits": [scalar_min, scalar_max],
                   "scalar_sweep": [args.open_grip, args.closed_grip],
                   "self_collision": True, "adjacent_collision": False,
                   "finger_min_rad": low.tolist(), "finger_max_rad": high.tolist(),
                   "contact_steps": sum(row[3] > 0 for row in trace),
                   "max_contact_force_N": max((row[4] for row in trace), default=0),
                   "contact_pairs": sorted(contact_pairs)}
        if args.record:
            args.record.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
            np.savez_compressed(args.record.with_suffix(".npz"),
                t=[r[0] for r in trace], scalar=[r[1] for r in trace],
                q=[r[2] for r in trace], contacts=[r[3] for r in trace], force_N=[r[4] for r in trace])
        print(json.dumps(summary))
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        gs.destroy()
        render_tmp.cleanup()


if __name__ == "__main__":
    main()
