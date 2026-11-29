-- Settings shared by every layer of a layered track (no options of its own; the
-- roboracer_cartographer_layer_N.lua files include it). See warptracer_bridge's layer_mapper:
-- it starts each layer's trajectories and places each layer's map frame in map itself.
options.publish_to_tf = false
options.publish_tracked_pose = true
-- layer_mapper turns each tracked pose into map -> odom; 50 Hz is plenty (default 200 Hz).
options.pose_publish_period_sec = 0.02

-- Beams with no return arrive at range_max and clear this much free space; 3 m filled
-- the bridge deck, where the LiDAR sees over the walls, without clearing walls (5 m leaked).
TRAJECTORY_BUILDER_2D.missing_data_ray_length = 3

-- No full-map searches: layer_mapper starts every return to a layer close to where the car
-- is, so the local search finds it, and full-map matches between look-alike parts of a
-- track (the bridge figure eight's two loops) once rotated a whole layer map by 137 deg.
POSE_GRAPH.global_sampling_ratio = 0
-- ...and keep every trajectory linked to the ones it started from, so a return to a layer
-- is matched against the earlier trips with the bounded local search (7 m, 30 deg) however
-- long ago they were linked (default: only for 10 s, then full-map searches only).
POSE_GRAPH.global_constraint_search_after_n_seconds = 1e9
