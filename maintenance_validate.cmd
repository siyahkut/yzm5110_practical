@echo off
python scripts/validate_dataset.py --schema 2.0 ^
 --annotations data/annotations/maintenance_all.jsonl ^
 --domain data/domain/workspaces/mnt_001.json data/domain/instructions/mnt_001.json data/domain/requirements/mnt_001.json ^
 --domain data/domain/workspaces/mnt_002.json data/domain/instructions/mnt_002.json data/domain/requirements/mnt_002.json ^
 --domain data/domain/workspaces/mnt_007.json data/domain/instructions/mnt_007.json data/domain/requirements/mnt_007.json ^
 --domain data/domain/workspaces/mnt_003.json data/domain/instructions/mnt_003.json data/domain/requirements/mnt_003.json ^
 --domain data/domain/workspaces/mnt_004.json data/domain/instructions/mnt_004.json data/domain/requirements/mnt_004.json ^
 --domain data/domain/workspaces/mnt_005.json data/domain/instructions/mnt_005.json data/domain/requirements/mnt_005.json ^
 --manifest data/manifests/maintenance_all.jsonl
