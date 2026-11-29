-- Layer 1 of a layered track; see roboracer_cartographer_layer.lua.
include "roboracer_cartographer.lua"
include "roboracer_cartographer_layer.lua"
options.map_frame = "layer_1_map"

-- Upper layers are mostly ramps: corridors whose walls fix the car's heading and sideways
-- position but not its position along them, so trust odometry for translation (100x the
-- default prior, 10) and less so for heading (10x, default 40). On the bridge replay (2% odometry
-- scale error) this gave 69-75% of layer 1's occupied cells on true walls with a 0.001 rad/s gyro
-- bias but ~30% at 0.005 rad/s; the default 40 holds ~50% at either, so use 40 if the gyro drifts.
TRAJECTORY_BUILDER_2D.ceres_scan_matcher.translation_weight = 1000
TRAJECTORY_BUILDER_2D.ceres_scan_matcher.rotation_weight = 400
-- And no loop closures: matching a return trip against an earlier one slides it along the
-- corridor (metres off on the bridge, even with exact odometry). Each trip stands alone,
-- started at the pose carried over from the floor.
POSE_GRAPH.constraint_builder.sampling_ratio = 0

return options
