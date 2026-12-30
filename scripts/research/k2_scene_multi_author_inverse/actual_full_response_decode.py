"""Source-free native decoder for frozen full-response inverse packets.
Reuses exact prior native packet/SG2MR decoder, only selects schema-specific full response."""
import argparse
import actual_joint_inverse as ji
from actual_full_response_inverse import full_response
orig=ji.inputs
def required(ctx,pairs,used=set(range(ji.NI))):
 return orig(ctx,pairs,set(used)|{0,1})
ji.inputs=required;ji.render=full_response
p=argparse.ArgumentParser();p.add_argument('arm',choices=['single_full','paired_full']);a=p.parse_args();ji.decode(a.arm)
