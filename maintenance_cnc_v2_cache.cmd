@echo off
python scripts/build_feature_cache.py --image-size 448 --serialization-mode natural --storage-dtype float32 --index-name maintenance_cnc_all_v2_natural ^
 --annotations data/annotations/maintenance_cnc_all_v2.jsonl ^
 --domain data/domain/workspaces/mnt_001.json data/domain/instructions/mnt_001.json data/domain/requirements/mnt_001.json ^
 --domain data/domain/workspaces/mnt_002.json data/domain/instructions/mnt_002.json data/domain/requirements/mnt_002.json ^
 --domain data/domain/workspaces/mnt_007.json data/domain/instructions/mnt_007.json data/domain/requirements/mnt_007.json ^
 --domain data/domain/workspaces/mnt_003.json data/domain/instructions/mnt_003.json data/domain/requirements/mnt_003.json ^
 --domain data/domain/workspaces/mnt_004.json data/domain/instructions/mnt_004.json data/domain/requirements/mnt_004.json ^
 --domain data/domain/workspaces/mnt_005.json data/domain/instructions/mnt_005.json data/domain/requirements/mnt_005.json ^
 --domain data/domain/workspaces/cnc_001.json data/domain/instructions/cnc_001.json data/domain/requirements/cnc_001.json ^
 --domain data/domain/workspaces/cnc_002.json data/domain/instructions/cnc_002.json data/domain/requirements/cnc_002.json ^
 --domain data/domain/workspaces/cnc_004.json data/domain/instructions/cnc_004.json data/domain/requirements/cnc_004.json ^
 --domain data/domain/workspaces/cnc_005.json data/domain/instructions/cnc_005.json data/domain/requirements/cnc_005.json ^
 --domain data/domain/workspaces/cnc_006.json data/domain/instructions/cnc_006.json data/domain/requirements/cnc_006.json ^
 --domain data/domain/workspaces/cnc_003.json data/domain/instructions/cnc_003.json data/domain/requirements/cnc_003.json ^
 --manifest data/manifests/maintenance_cnc_all_v2.jsonl
