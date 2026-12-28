node Coord ShaderNodeTexCoord

node BrushMap ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(0.72,830.0,1.0)

node BrushGrain ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=1.0
  in Detail=0.8
  in Roughness=0.49

node CrossMap ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(360.0,115.0,1.0)

node CrossGrain ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=1.0
  in Detail=1.0
  in Roughness=0.55

node BaseNormal ShaderNodeNormalMap
  prop space='TANGENT'
  in Strength=1.0
  in Color=(0.4943325,0.494648,0.9999392,1.0)

node CrossBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.000048

node BrushBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.000157

node Warp ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=10.5
  in Detail=1.3
  in Roughness=0.55

node WarpAmplitude ShaderNodeVectorMath
  prop operation='SCALE'
  in Scale=0.075

node WarpedCoord ShaderNodeVectorMath
  prop operation='ADD'
  in Vector
  in Vector

node ScratchCurves ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=16.0
  in Randomness=1.0

node NarrowScratch ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHERSTEP'
  in From Min=0.001
  in From Max=0.018
  in To Min=1.0
  in To Max=0.0

node FragmentNoise ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=14.0
  in Detail=2.0
  in Roughness=0.5

node FragmentMask ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHSTEP'
  in From Min=0.45
  in From Max=0.64
  in To Min=0.0
  in To Max=1.0

node BrokenScratch ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node SecondScratchMapping ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(1.0,0.73,1.0)
  in Rotation=(0.0,0.0,0.71)
  in Location=(4.1,-2.7,0.2)

node SecondCurves ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=12.0
  in Randomness=1.0

node SecondNarrow ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHERSTEP'
  in From Min=0.001
  in From Max=0.014
  in To Min=0.78
  in To Max=0.0

node SecondFragmentNoise ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=17.0
  in Detail=1.5
  in Roughness=0.55

node SecondFragmentMask ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHSTEP'
  in From Min=0.52
  in From Max=0.69
  in To Min=0.0
  in To Max=1.0

node SecondBrokenScratch ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node MergedScratches ShaderNodeMath
  prop operation='MAXIMUM'
  in Value
  in Value

node ScratchBump ShaderNodeBump
  prop invert=True
  in Strength=1.0
  in Distance=0.000152

node BSDF ShaderNodeBsdfPrincipled
  prop distribution='GGX'
  in Base Color=(0.08290439,0.05554865,0.02036025,1.0)
  in Metallic=1.0
  in Roughness=0.2
  in Alpha=1.0

node Output ShaderNodeOutputMaterial

link Coord.Object -> BrushMap.Vector
link BrushMap.Vector -> BrushGrain.Vector
link Coord.Object -> CrossMap.Vector
link CrossMap.Vector -> CrossGrain.Vector
link CrossGrain.Fac -> CrossBump.Height
link BaseNormal.Normal -> CrossBump.Normal
link CrossBump.Normal -> BrushBump.Normal
link BrushGrain.Fac -> BrushBump.Height
link Coord.Object -> Warp.Vector
link Warp.Color -> WarpAmplitude.Vector
link Coord.Object -> WarpedCoord.Vector
link WarpAmplitude.Vector -> WarpedCoord.Vector
link WarpedCoord.Vector -> ScratchCurves.Vector
link ScratchCurves.Distance -> NarrowScratch.Value
link Coord.Object -> FragmentNoise.Vector
link FragmentNoise.Fac -> FragmentMask.Value
link NarrowScratch.Result -> BrokenScratch.Value
link FragmentMask.Result -> BrokenScratch.Value
link WarpedCoord.Vector -> SecondScratchMapping.Vector
link SecondScratchMapping.Vector -> SecondCurves.Vector
link SecondCurves.Distance -> SecondNarrow.Value
link SecondScratchMapping.Vector -> SecondFragmentNoise.Vector
link SecondFragmentNoise.Fac -> SecondFragmentMask.Value
link SecondNarrow.Result -> SecondBrokenScratch.Value
link SecondFragmentMask.Result -> SecondBrokenScratch.Value
link BrokenScratch.Value -> MergedScratches.Value
link SecondBrokenScratch.Value -> MergedScratches.Value
link MergedScratches.Value -> ScratchBump.Height
link BrushBump.Normal -> ScratchBump.Normal
link ScratchBump.Normal -> BSDF.Normal
link BSDF.BSDF -> Output.Surface
