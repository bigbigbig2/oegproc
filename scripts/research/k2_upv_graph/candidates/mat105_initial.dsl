node UV ShaderNodeTexCoord

node Stretch ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(2.1,1.15,1.0)
  in Rotation=(0.0,0.0,0.055)

node Warp ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=9.0
  in Detail=3.0
  in Roughness=0.63

node WarpAmplitude ShaderNodeVectorMath
  prop operation='SCALE'
  in Scale=0.21

node WarpedCoordinates ShaderNodeVectorMath
  prop operation='ADD'
  in Vector
  in Vector

node PlateBoundaries ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=8.0
  in Randomness=0.91

node PlateRelief ShaderNodeMapRange
  prop interpolation_type='SMOOTHERSTEP'
  prop data_type='FLOAT'
  in From Min=0.014
  in From Max=0.19
  in To Min=0.0
  in To Max=1.0

node SecondaryFractures ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=24.0
  in Randomness=1.0

node FractureRelief ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.0
  in From Max=0.105
  in To Min=0.0
  in To Max=0.16

node FlakeVariation ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=31.0
  in Detail=3.0
  in Roughness=0.72

node FlakeAmplitude ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.32

node CoarseHeight ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node LayeredHeight ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node FibrousCoordinates ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(1.8,0.9,1.0)

node FineBark ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=145.0
  in Detail=2.5
  in Roughness=0.72
  in Distortion=0.24

node FineBump ShaderNodeBump
  in Strength=0.8
  in Distance=0.0021

node PlateBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.017

node HueVariation ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=5.8
  in Detail=2.7
  in Roughness=0.61

node HueAmplitude ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.44

node PlateTone ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.51

node ToneSum ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node FineTone ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.16

node BarkTone ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node BarkPalette ShaderNodeValToRGB
  ramp (0.031,0.019,0.012,1.0) 0.0
  ramp (0.040,0.024,0.015,1.0) 0.22
  ramp (0.054,0.034,0.021,1.0) 0.45
  ramp (0.066,0.044,0.030,1.0) 0.66
  ramp (0.090,0.073,0.060,1.0) 0.91
  ramp (0.115,0.100,0.084,1.0) 1.0

node MossMask ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.61
  in From Max=0.79
  in To Min=0.0
  in To Max=0.42

node MossTint ShaderNodeMix
  prop data_type='RGBA'
  prop factor_mode='UNIFORM'
  prop blend_type='MIX'
  in B=(0.042,0.050,0.025,1.0)

node BSDF ShaderNodeBsdfPrincipled
  prop distribution='GGX'
  in Metallic=0.0
  in Roughness=0.670
  in IOR=1.50
  in Alpha=1.0

node Output ShaderNodeOutputMaterial

link UV.Object -> Stretch.Vector
link Stretch.Vector -> Warp.Vector
link Warp.Color -> WarpAmplitude.Vector
link Stretch.Vector -> WarpedCoordinates.Vector
link WarpAmplitude.Vector -> WarpedCoordinates.Vector
link WarpedCoordinates.Vector -> PlateBoundaries.Vector
link PlateBoundaries.Distance -> PlateRelief.Value
link WarpedCoordinates.Vector -> SecondaryFractures.Vector
link SecondaryFractures.Distance -> FractureRelief.Value
link WarpedCoordinates.Vector -> FlakeVariation.Vector
link FlakeVariation.Fac -> FlakeAmplitude.Value
link PlateRelief.Result -> CoarseHeight.Value
link FractureRelief.Result -> CoarseHeight.Value
link CoarseHeight.Value -> LayeredHeight.Value
link FlakeAmplitude.Value -> LayeredHeight.Value
link UV.Object -> FibrousCoordinates.Vector
link FibrousCoordinates.Vector -> FineBark.Vector
link FineBark.Fac -> FineBump.Height
link LayeredHeight.Value -> PlateBump.Height
link FineBump.Normal -> PlateBump.Normal
link UV.Object -> HueVariation.Vector
link HueVariation.Fac -> HueAmplitude.Value
link PlateRelief.Result -> PlateTone.Value
link HueAmplitude.Value -> ToneSum.Value
link PlateTone.Value -> ToneSum.Value
link FlakeVariation.Fac -> FineTone.Value
link ToneSum.Value -> BarkTone.Value
link FineTone.Value -> BarkTone.Value
link BarkTone.Value -> BarkPalette.Fac
link HueVariation.Fac -> MossMask.Value
link MossMask.Result -> MossTint.Factor
link BarkPalette.Color -> MossTint.A
link MossTint.Result -> BSDF.Base Color
link PlateBump.Normal -> BSDF.Normal
link BSDF.BSDF -> Output.Surface
