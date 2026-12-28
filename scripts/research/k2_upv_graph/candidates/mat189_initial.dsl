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

node CrossBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.000018
  in Normal=(-0.011335,-0.010704,0.9998785)

node BrushBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.000065

node Warp ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=4.1
  in Detail=1.3
  in Roughness=0.55

node WarpAmplitude ShaderNodeVectorMath
  prop operation='SCALE'
  in Scale=0.33

node WarpedCoord ShaderNodeVectorMath
  prop operation='ADD'
  in Vector
  in Vector

node ScratchCurves ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=3.0
  in Randomness=1.0

node NarrowScratch ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHERSTEP'
  in From Min=0.0003
  in From Max=0.0043
  in To Min=1.0
  in To Max=0.0

node FragmentNoise ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=2.2
  in Detail=2.0
  in Roughness=0.5

node FragmentMask ShaderNodeMapRange
  prop data_type='FLOAT'
  prop interpolation_type='SMOOTHSTEP'
  in From Min=0.49
  in From Max=0.66
  in To Min=0.0
  in To Max=1.0

node BrokenScratch ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node ScratchBump ShaderNodeBump
  prop invert=True
  in Strength=1.0
  in Distance=0.000095

node BSDF ShaderNodeBsdfPrincipled
  prop distribution='GGX'
  in Base Color=(0.082919,0.055549,0.020424,1.0)
  in Metallic=1.0
  in Roughness=0.2
  in Alpha=1.0

node Output ShaderNodeOutputMaterial

link Coord.Object -> BrushMap.Vector
link BrushMap.Vector -> BrushGrain.Vector
link Coord.Object -> CrossMap.Vector
link CrossMap.Vector -> CrossGrain.Vector
link CrossGrain.Fac -> CrossBump.Height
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
link BrokenScratch.Value -> ScratchBump.Height
link BrushBump.Normal -> ScratchBump.Normal
link ScratchBump.Normal -> BSDF.Normal
link BSDF.BSDF -> Output.Surface
