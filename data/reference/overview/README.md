# Reference overview image (not included)

The venue photos are not published. To run the event pipeline, place one high-altitude top view of the field in which all
four ArUco markers are visible here, and point `event_pipeline.overview.reference_image` in `configs/mission.yaml`
(or `configs/venue.yaml`) at it. The competition run used `DJI_20260714155146_0073_D.JPG`.

The image is used only to build the 5000 × 4000 BEV map and its SIFT index at startup; its fire/damage state is never applied.
