"""Mac MuJoCo rollout using the official legacy Quanta X1 SDK URDF."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from .hybrid import rpy
from .run import ARMS, box, decode_actions, headers, pose, render, rotation, transform
from .trial200 import load_parts

SIDES = ("left", "right")
TABLE = .24
# Legacy SDK wrist-to-tip approximation. WALLX commands are interpreted at the tip.
TCP = [.107, 0, 0]


def build(robot, out, two_parts=False, *, populate_scene=None, pose_frame="tip", collision_meshes=None):
    model = ET.Element("mujoco")
    ET.SubElement(model, "compiler", angle="radian", fusestatic="false")
    ET.SubElement(model, "option", timestep=".002", integrator="implicitfast")
    assets = ET.SubElement(model, "asset")
    world = ET.SubElement(model, "worldbody")
    ET.SubElement(world, "geom", name="table", type="box", size=".31 .42 .025", pos=f".43 0 {TABLE-.025}", rgba=".68 .65 .59 1")
    if populate_scene is None:
        materials = list(load_parts())
        collision = {}
        if collision_meshes is not None:
            with np.load(collision_meshes) as archive:
                collision = dict(archive)
        props = [("blue", 1, -.13, ".24", ".06")]
        if two_parts:
            props.append(("green", 0, .13, ".15", ".04"))
        for color, part_index, y, body_mass, grip_mass in props:
            height = TABLE + (.030 if color == "green" else .019)
            part = ET.SubElement(world, "body", name=color, pos=f".39 {y} {height}")
            ET.SubElement(part, "freejoint", name=f"{color}_free")
            for index, (triangles, rgb) in enumerate(materials[part_index]):
                vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
                name = f"{color}_{index}"
                ET.SubElement(assets, "mesh", name=name,
                              vertex=" ".join(map(str, vertices.ravel())),
                              face=" ".join(map(str, faces.ravel())))
                geom_name = ("prop_white" if index else "prop_blue") if color == "blue" else name
                ET.SubElement(part, "geom", name=geom_name, type="mesh", mesh=name,
                              mass=grip_mass if index else body_mass,
                              rgba=" ".join(str(x/255) for x in rgb)+" 1", friction="1.2 .01 .001")
                if collision:
                    part[-1].attrib.update(contype="0", conaffinity="0")
            if collision:
                hulls = [key[:-2] for key in sorted(collision) if key.startswith(color+"_") and key.endswith("_v")]
                if not hulls:
                    raise ValueError(f"Collision archive has no hulls for {color}")
                for name in hulls:
                    ET.SubElement(assets, "mesh", name=name,
                                  vertex=" ".join(map(str, collision[name+"_v"].ravel())),
                                  face=" ".join(map(str, collision[name+"_f"].ravel())))
                    ET.SubElement(part, "geom", name=f"collision_{name}", type="mesh",
                                  mesh=name, mass="0", friction="1.2 .01 .001")
    else:
        populate_scene(world)
    if robot.suffix.lower() in (".usd", ".usda", ".usdc"):
        from mujoco import usd  # Register the OpenUSD decoder.

        imported = ET.fromstring(mj.MjSpec.from_file(str(robot)).to_xml())
        assets.extend(imported.find("asset"))
        base = imported.find("worldbody/body")
        for free_joint in base.findall("joint"):
            if free_joint.get("type") == "free":
                base.remove(free_joint)
        for node in base.iter():
            name = node.get("name")
            if name:
                node.set("name", name.rsplit("/", 1)[-1] if node.tag != "geom" else name)
        for side in SIDES:
            gripper = next(node for node in base.iter("body")
                           if node.get("name") == f"{side}_arm_gripper_base_link")
            ET.SubElement(gripper, "site", name=f"{side}_tcp", pos=".217 0 -.01" if pose_frame == "tip" else "0 0 0", size=".001")
        world.append(base)
        path = out / "scene.xml"
        ET.ElementTree(model).write(path)
        return mj.MjModel.from_xml_path(str(path)), None

    urdf = robot
    root = ET.parse(urdf).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    links = {link.get("name"): link for link in root.findall("link")}
    seen = {}
    fingers = {}
    def visit(name, body):
        for item in links[name].findall("visual"):
            mesh = item.find("geometry/mesh")
            if mesh is None:
                continue
            file = (urdf.parent / mesh.get("filename")).resolve()
            if file not in seen:
                seen[file] = f"robot_{len(seen)}"
                ET.SubElement(assets, "mesh", name=seen[file], file=str(file))
            origin = item.find("origin")
            finger = name.endswith(("gripper_left_link", "gripper_right_link"))
            attributes = {"type":"mesh", "mesh":seen[file], "pos":origin.get("xyz"),
                          "euler":origin.get("rpy"), "rgba":".33 .37 .43 1", "density":"450"}
            if finger:
                attributes.update(friction="1.4 .015 .001")
            else:
                attributes.update(contype="0", conaffinity="0")
            ET.SubElement(body, "geom", **attributes)
        if name.endswith("gripper_base_link"):
            side = name.split("_")[0]
            ET.SubElement(body, "site", name=f"{side}_tcp", pos=" ".join(map(str,TCP)), size=".001")
        for child, joint in joints.items():
            if joint.find("parent").get("link") != name or "_motor_link" in child or "_camera" in child:
                continue
            origin = joint.find("origin")
            node = ET.SubElement(body, "body", name=child, pos=origin.get("xyz"), euler=origin.get("rpy"))
            kind = joint.get("type")
            if kind != "fixed":
                limit = joint.find("limit")
                name_joint = joint.get("name")
                ET.SubElement(node, "joint", name=name_joint, type="hinge" if kind=="revolute" else "slide",
                              axis=joint.find("axis").get("xyz"), range=f"{limit.get('lower')} {limit.get('upper')}")
                mimic = joint.find("mimic")
                if mimic is not None:
                    fingers[name_joint] = float(mimic.get("multiplier"))
            visit(child, node)
    for side, y in zip(SIDES, (.24, -.24)):
        name = side+"_arm_base_link"
        visit(name, ET.SubElement(world,"body",name=name,pos=f"0 {y} .14"))
    path=out/"scene.xml"
    ET.ElementTree(model).write(path)
    return mj.MjModel.from_xml_path(str(path)), fingers


class Station:
    def __init__(self, urdf, out, two_parts=False, *, populate_scene=None, pose_frame="tip", collision_meshes=None):
        self.model, self.fingers = build(urdf, out, two_parts, populate_scene=populate_scene, pose_frame=pose_frame, collision_meshes=collision_meshes)
        self.data = mj.MjData(self.model)
        self.props = (("blue", "green") if two_parts else ("blue",)) if populate_scene is None else ("cup",)
        for name in self.props if populate_scene is None else ():
            address = self.model.joint(f"{name}_free").qposadr[0]
            self.data.qpos[address+3:address+7] = [.70710678,.70710678,0,0]
        self.first_arm_qpos = 7 * len(self.props)
        self.first_arm_dof = 6 * len(self.props)
        self.q = {}
        for side in SIDES:
            self.q[side] = [self.model.joint(f"{side}_arm_joint{i}").qposadr[0] for i in range(1,7)]
        self.opening = dict.fromkeys(SIDES, .9)
        self.surface = []
        for geom in range(self.model.ngeom):
            mesh = self.model.geom_dataid[geom]
            if populate_scene is not None and self.model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
                if self.model.geom(geom).name == "table":
                    continue
                self.surface.append((geom, box(np.zeros(3), self.model.geom_size[geom]),
                                     np.round(self.model.geom_rgba[geom, :3] * 255).astype(int)))
                continue
            if (self.model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH
                    or "/collisions/" in self.model.geom(geom).name
                    or self.model.geom(geom).name.startswith("collision_")):
                continue
            v, n = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            f, k = self.model.mesh_faceadr[mesh], self.model.mesh_facenum[mesh]
            tri = self.model.mesh_vert[v:v+n][self.model.mesh_face[f:f+k]]
            self.surface.append((geom, tri,
                                 np.round(self.model.geom_rgba[geom,:3]*255).astype(int)))
        # Keep the physical home pose fixed across wire-frame experiments.
        home_x, home_z = (.073, .38) if pose_frame == "base" else (.29, .37)
        for side,y in zip(SIDES,(.19,-.19)):
            self.ik(side,np.array([home_x,y,home_z]),np.eye(3),100)
        self.step_physics(80)

    def ik(self, side, xyz, orientation, iterations):
        data, model = self.data, self.model
        site=model.site(f"{side}_tcp").id
        indices=self.q[side]
        jpos=np.zeros((3,model.nv))
        jrot=np.zeros_like(jpos)
        for _ in range(iterations):
            mj.mj_kinematics(model,data)
            mj.mj_comPos(model,data)
            matrix=data.site_xmat[site].reshape(3,3)
            delta=.5*sum(np.cross(matrix[:,i],orientation[:,i]) for i in range(3))
            error=np.r_[xyz-data.site_xpos[site], .3*delta]
            mj.mj_jacSite(model,data,jpos,jrot,site)
            dofs=indices[0]-len(self.props)
            jac=np.vstack((jpos,.3*jrot))[:,dofs:dofs+6]
            update=jac.T@np.linalg.solve(jac@jac.T+.002*np.eye(6),error)
            limits=np.array([model.joint(f"{side}_arm_joint{i}").range for i in range(1,7)])
            data.qpos[indices]=np.clip(data.qpos[indices]+np.clip(update,-.035,.035),limits[:,0],limits[:,1])
        mj.mj_forward(model,data)

    def step_physics(self, count):
        if self.fingers is None:
            for side in SIDES:
                drive = self.opening[side] * (1.89 / 1.526)
                right = np.radians(4.1827) - .5 * drive
                for suffix, value in (("", drive), ("_left_joint", -right), ("_right_joint", right)):
                    joint = self.model.joint(f"{side}_arm_gripper{suffix}")
                    self.data.qpos[joint.qposadr[0]] = np.clip(value, *joint.range)
        for name,multiplier in (self.fingers or {}).items():
            joint=self.model.joint(name)
            side=name.split("_")[0]
            self.data.qpos[joint.qposadr[0]]=multiplier*self.opening[side]
        fixed=self.data.qpos[self.first_arm_qpos:].copy()
        for _ in range(count):
            self.data.qpos[self.first_arm_qpos:]=fixed
            self.data.qvel[self.first_arm_dof:]=0
            mj.mj_step(self.model,self.data)
        self.data.qpos[self.first_arm_qpos:]=fixed
        self.data.qvel[self.first_arm_dof:]=0
        mj.mj_forward(self.model,self.data)

    def observation(self, official_wrist_optics=False):
        data=self.data
        scene=[(transform(tri, pose(data.geom_xmat[i].reshape(3,3),data.geom_xpos[i])),color)
               for i,tri,color in self.surface]
        cameras={"front":(np.array([.83,0,.70]),np.array([.32,0,.29]))}
        options = {}
        state={}
        for side,key in zip(SIDES,ARMS):
            tcp=data.site(f"{side}_tcp")
            matrix=tcp.xmat.reshape(3,3)
            xyz=tcp.xpos.copy()
            state[key]={"position":xyz.tolist(),"rotation_rpy":rpy(matrix).tolist(),"gripper":self.opening[side]}
            if self.fingers is None:
                camera = data.body(f"{side}_arm_gripper_camera_color_frame")
                eye = camera.xpos.copy()
                target = eye + .25 * camera.xmat.reshape(3, 3)[:, 2]
            else:
                eye=xyz+matrix@np.array([-.065,0,.09])
                target=xyz+matrix@np.array([.10,0,-.085])
            if np.linalg.norm(np.cross(target-eye,[0,0,1]))<1e-6:
                target[0]+=.001
            cameras[f"{side}_wrist"]=eye,target
            if official_wrist_optics:
                options[f"{side}_wrist"] = {"focal": 320 / np.radians(89.6), "fisheye": True,
                                            "camera_up": -camera.xmat.reshape(3, 3)[:, 1]}
        images={key:render(scene,*cam,**options.get(key, {})) for key,cam in cameras.items()}
        return images,state

    def contacts(self):
        pairs = set()
        for contact in self.data.contact:
            names = tuple(sorted(self.model.body(self.model.geom_bodyid[i]).name
                                 for i in (contact.geom1, contact.geom2)))
            if any(name in self.props for name in names):
                pairs.add(names)
        return sorted(pairs)

    def white_mesh_distance(self):
        # Offline diagnostic, using the white material surface (pad and arrow).
        geom = self.model.geom("prop_white").id
        mesh = self.model.geom_dataid[geom]
        start = self.model.mesh_vertadr[mesh]
        end = start + self.model.mesh_vertnum[mesh]
        frame = pose(self.data.geom_xmat[geom].reshape(3, 3), self.data.geom_xpos[geom])
        points = transform(self.model.mesh_vert[start:end], frame)
        site = self.data.site("right_tcp")
        tip = site.xpos
        if self.fingers is None:
            tip = tip + site.xmat.reshape(3, 3) @ (np.array([.217, 0, -.01]) - self.model.site("right_tcp").pos)
        return float(np.linalg.norm(points - tip, axis=1).min() * 1000)

    def execute(self, actions, index):
        diagnostics = {}
        for side, frames in zip(SIDES,actions):
            row=frames[index]
            target=row[:3].copy()
            orientation = rotation(row[3:6])
            site = self.model.site(f"{side}_tcp")
            offset = np.array([.217, 0, -.01]) - site.pos if self.fingers is None else np.zeros(3)
            min_z = TABLE + .012 - (orientation @ offset)[2]
            target[2] = max(min_z, target[2])
            self.ik(side,target,orientation,8)
            self.opening[side]=float(np.clip(row[6],0,1.526))
            actual = self.data.site(f"{side}_tcp").xpos
            diagnostics[side] = {
                "requested_tcp_m": row[:3].tolist(),
                "table_clamp_mm": float((target[2] - row[2]) * 1000),
                "ik_error_mm": float(np.linalg.norm(actual - target) * 1000),
            }
        self.step_physics(17)
        return diagnostics


DEFAULT_INSTRUCTION = "Grasp the white pad on the blue body with the right gripper and lift it off the table."


async def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    station=Station(args.robot or args.urdf,args.out,args.two_parts,pose_frame=args.pose_frame, collision_meshes=args.collision_meshes)
    initial_z = {name: float(station.data.body(name).xpos[2]) for name in station.props}
    trace=[]
    def capture(command=None):
        images,state=station.observation(args.official_wrist_optics)
        folder=args.out/f"{len(trace):03}"
        folder.mkdir()
        for name,data in images.items():
            (folder/f"{name}.jpg").write_bytes(data)
        trace.append({
            "state": state,
            "prop_lift_mm": float((station.data.body("blue").xpos[2]-initial_z["blue"])*1000),
            "part_lift_mm": {name: float((station.data.body(name).xpos[2]-initial_z[name])*1000)
                             for name in station.props},
            "right_tcp_to_white_mesh_mm": station.white_mesh_distance(),
            "command": command,
            "prop_contacts": station.contacts(),
        })
        return images,state,folder
    (args.out / "settings.json").write_text(json.dumps({"instruction": args.instruction, "chunks": args.chunks, "two_parts": args.two_parts, "robot_asset": (args.robot or args.urdf).name, "pose_frame": args.pose_frame, "official_wrist_optics": args.official_wrist_optics}, indent=2))
    images,state,folder=capture()
    if not args.preview:
        async with connect(WALLX_URL,additional_headers=headers(args),proxy=None,ping_interval=None,compression=None,max_size=MAX_FRAME_BYTES) as ws:
            unpack(await asyncio.wait_for(ws.recv(),90))
            for _ in range(args.chunks):
                request={"instruction":args.instruction,
                         "normalization":"provided","embodiment":"quanta_x1_pro/gripper-g",
                         "observation":{"images":{k:base64.b64encode(v).decode() for k,v in images.items()},"state":state}}
                validate_request(request)
                await ws.send(pack(request))
                reply=await asyncio.wait_for(ws.recv(),90)
                (folder/"wallx.msgpack").write_bytes(reply)
                actions=decode_actions(unpack(reply))
                for index in range(6):
                    command = station.execute(actions,index)
                    images,state,folder=await asyncio.to_thread(capture, command)
                (args.out/"trace.json").write_text(json.dumps(trace,indent=2))
                print(f"block {len(trace)//6}: lift {trace[-1]['prop_lift_mm']:.1f} mm",flush=True)
    (args.out/"trace.json").write_text(json.dumps(trace,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--urdf", type=Path)
    source.add_argument("--robot", type=Path, help="Official G-gripper USD asset")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--guide-key",type=Path)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--chunks",type=int,default=8)
    parser.add_argument("--official-wrist-optics", action="store_true")
    parser.add_argument("--collision-meshes", type=Path)
    parser.add_argument("--pose-frame", choices=("tip", "base"), default="tip")
    parser.add_argument("--two-parts", action="store_true")
    parser.add_argument("--preview",action="store_true")
    args = parser.parse_args()
    if (args.official_wrist_optics or args.pose_frame == "base") and not args.robot:
        parser.error("The base-frame diagnostic requires the official USD")
    if args.robot and args.robot.suffix.lower() not in (".usd", ".usda", ".usdc"):
        parser.error("--robot expects an OpenUSD file")
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    asyncio.run(run(args))
