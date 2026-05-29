# CAD-to-Sim Worklog

## Target Asset
- Name: Custom Industrial Inspection Tray
- Purpose: Process-line target object for Replicator / YOLO / VLA demo
- Security: No internal semiconductor carrier geometry used

## Source
- Type: Public CAD or self-created dummy geometry
- Original file: assets/cad_to_sim/source/custom_inspection_tray.step
- Converted file: assets/cad_to_sim/usd/custom_inspection_tray.usd

## Blender Cleanup
- Import CAD or mesh
- Separate body / handle / marker parts
- Set origin using 3D Cursor
- Check scale in meter units
- Clean normals
- Assign simple PBR materials
- Export USD

## Isaac Sim Setup
- Add USD reference under /World/Process_Line/InspectionTray
- Add collision approximation
- Add rigid body if needed
- Add semantic label: inspection_tray or target_part
- Validate visibility in CinematicCamera and ShoulderCamera

## Validation
- Visible in Hero Scene
- Included in Replicator RGB
- Included in semantic segmentation
- Included in 2D bounding box annotation
