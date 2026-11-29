UCMCTrack Camera Calibration Assets (CS331 UA-DETRAC)
====================================================
Included from https://github.com/zaabinh/CS331-Vehicle-Tracking (commit e1f77470606d2d02ca298d6ee3172fa845d5ee34):
- cameras_approved_h_v1.json : 10/40 Test sequences with human-reviewed homographies (and 12/12 Val reviewed).
- test_camera_drafts.json    : 30/40 remaining Test sequences with 4-point road-plane quadrilaterals.
  -> Automatically fitted via OpenCV cv2.getPerspectiveTransform in multi_tracker_test.ipynb Cell 18 (status='draft_auto_fitted').

Upgrade to 100/100 Reviewed Homographies:
- If you obtain teammate Binh's final reviewed registry file (e.g. 'registry_reviewed_h100_7f16c297.json' or 'registry.json'),
  simply upload it into this folder (CS331_Colab/calibration/ucmctrack/).
- multi_tracker_test.ipynb automatically prioritizes 'registry_reviewed_h100_7f16c297.json' > 'registry_reviewed_h100.json' > 'registry.json' > 'cameras_approved_h_v1.json'.
