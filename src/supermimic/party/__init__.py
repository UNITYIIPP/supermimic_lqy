"""PartyMimic training recipe on the SuperMimic (mjlab) framework.

The learning side (observation / goal layout, networks, world-model and policy
updates, optimizers, reset and imagination-start allocation) follows PartyMimic
(MIT, see ``third_party/partymimic/LICENSE``). Collection runs on this
repository's mjlab tracking environment with its robot model, control parameters,
domain randomization and actuator delay.

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world
linear / angular velocity of the root link, joint positions and velocities.
"""
