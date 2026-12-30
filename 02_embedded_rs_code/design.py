"""The original key/prompt grid with fresh predeclared paired randomness."""
from pathlib import Path
from deps import base_runtime as base
from modulation import METHODS

HERE=Path(__file__).resolve().parent
CHANNELS=("clean","jpeg50","jpeg30","resize256","crop410")


def protocol():
    p=base.read_json(HERE/"protocol.json")
    if p["methods"]!=list(METHODS) or p["channels"]!=list(CHANNELS):
        raise ValueError("Protocol and execution differ")
    return p


def selection(mode,start):
    if type(start) is not int:
        raise ValueError("Integer shard boundary required")
    if mode=="smoke" and start==0:
        return [(10,20)]
    if mode!="formal" or start not in range(0,128,4):
        raise ValueError("Invalid fixed ECC shard")
    return [(i//16,i%16) for i in range(start,start+4)]


def inputs(mode,key,prompt):
    p=base.read_json(HERE/"input_protocol.json")
    parent=base.read_json(HERE/"parent_protocol.json")
    if {k for k in set(p)|set(parent) if p.get(k)!=parent.get(k)}!={"seed","study_id"} or p["seed"]!=2026092107:
        raise ValueError("Unapproved input-protocol changes")
    if (mode=="formal" and (key not in range(8) or prompt not in range(16))) or (mode=="smoke" and (key,prompt)!=(10,20)):
        raise ValueError("Input outside fixed sample grid")
    if mode not in ("formal","smoke"):
        raise ValueError(mode)
    return base.case_inputs(p,"sd15","test" if mode=="formal" else "smoke",key,prompt)
