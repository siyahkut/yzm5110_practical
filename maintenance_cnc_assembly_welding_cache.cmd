@echo off
cd /d "%~dp0"
python scripts/build_feature_cache.py --image-size 448 --serialization-mode natural --storage-dtype float32 --index-name maintenance_cnc_assembly_welding_all_natural ^
 --annotations data/annotations/maintenance_cnc_assembly_welding_all.jsonl ^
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
 --domain data/domain/workspaces/asm_001.json data/domain/instructions/asm_001.json data/domain/requirements/asm_001.json ^
 --domain data/domain/workspaces/asm_002.json data/domain/instructions/asm_002.json data/domain/requirements/asm_002.json ^
 --domain data/domain/workspaces/asm_003.json data/domain/instructions/asm_003.json data/domain/requirements/asm_003.json ^
 --domain data/domain/workspaces/asm_004.json data/domain/instructions/asm_004.json data/domain/requirements/asm_004.json ^
 --domain data/domain/workspaces/asm_005.json data/domain/instructions/asm_005.json data/domain/requirements/asm_005.json ^
 --domain data/domain/workspaces/asm_006.json data/domain/instructions/asm_006.json data/domain/requirements/asm_006.json ^
 --domain data/domain/workspaces/wld_001.json data/domain/instructions/wld_001.json data/domain/requirements/wld_001.json ^
 --domain data/domain/workspaces/wld_002.json data/domain/instructions/wld_002.json data/domain/requirements/wld_002.json ^
 --domain data/domain/workspaces/wld_003.json data/domain/instructions/wld_003.json data/domain/requirements/wld_003.json ^
 --domain data/domain/workspaces/wld_004.json data/domain/instructions/wld_004.json data/domain/requirements/wld_004.json ^
 --domain data/domain/workspaces/wld_005.json data/domain/instructions/wld_005.json data/domain/requirements/wld_005.json ^
 --domain data/domain/workspaces/wld_006.json data/domain/instructions/wld_006.json data/domain/requirements/wld_006.json ^
 --manifest data/manifests/maintenance_cnc_assembly_welding_all.jsonl
