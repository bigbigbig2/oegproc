node Coordinates ShaderNodeTexCoord

node VerticalShape ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(1.48,0.46,1.0)
  in Rotation=(0.0,0.0,0.048)

node SlowBend ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=3.1
  in Detail=2.0
  in Roughness=0.53

node SlowBendAmount ShaderNodeVectorMath
  prop operation='SCALE'
  in Scale=0.17

node BentCoordinates ShaderNodeVectorMath
  prop operation='ADD'
  in Vector
  in Vector

node RaggedEdges ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=15.0
  in Detail=2.4
  in Roughness=0.67

node RaggedAmount ShaderNodeVectorMath
  prop operation='SCALE'
  in Scale=0.038

node BarkCoordinates ShaderNodeVectorMath
  prop operation='ADD'
  in Vector
  in Vector

node MainGrooves ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=6.7
  in Randomness=0.94

node RidgeProfile ShaderNodeMapRange
  prop interpolation_type='SMOOTHERSTEP'
  prop data_type='FLOAT'
  in From Min=0.017
  in From Max=0.31
  in To Min=0.0
  in To Max=1.0

node RidgeIdentity ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='F1'
  in Scale=6.7
  in Randomness=0.94

node RidgeThickness ShaderNodeMapRange
  prop interpolation_type='LINEAR'
  prop data_type='FLOAT'
  in From Min=0.0
  in From Max=1.0
  in To Min=0.55
  in To Max=1.13

node BroadRaisedRidges ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node PlateShape ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(0.92,1.7,1.0)
  in Rotation=(0.0,0.0,-0.16)

node PlateEdges ShaderNodeTexVoronoi
  prop voronoi_dimensions='2D'
  prop feature='DISTANCE_TO_EDGE'
  in Scale=13.4
  in Randomness=1.0

node PlateProfile ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.012
  in From Max=0.19
  in To Min=0.0
  in To Max=1.0

node PlateZones ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=5.7
  in Detail=2.0
  in Roughness=0.60

node PlateZoneAmplitude ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.32
  in From Max=0.66
  in To Min=0.075
  in To Max=0.32

node BrokenFlakes ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node AttachedFlakes ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node SurfaceRelief ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node NearGrooves ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.025
  in From Max=0.18
  in To Min=1.0
  in To Max=0.15

node NearPlateFractures ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.015
  in From Max=0.075
  in To Min=0.72
  in To Max=0.08

node FineReliefMask ShaderNodeMath
  prop operation='MAXIMUM'
  in Value
  in Value

node FibrousCoordinates ShaderNodeMapping
  prop vector_type='POINT'
  in Scale=(1.4,0.9,1.0)

node FineFibers ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=94.0
  in Detail=2.4
  in Roughness=0.68
  in Distortion=0.17

node FineBump ShaderNodeBump
  in Distance=0.0018

node RidgeBump ShaderNodeBump
  in Strength=1.0
  in Distance=0.038

node ColorVariation ShaderNodeTexNoise
  prop noise_dimensions='3D'
  in Scale=19.0
  in Detail=2.6
  in Roughness=0.62

node ColorVariationAmount ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.27

node RidgeColorAmount ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.51

node BroadTone ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node PlateColorAmount ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value=0.29

node LayeredTone ShaderNodeMath
  prop operation='ADD'
  in Value
  in Value

node BarkPalette ShaderNodeValToRGB
  ramp (0.029,0.017,0.010,1.0) 0.0
  ramp (0.040,0.024,0.015,1.0) 0.20
  ramp (0.056,0.035,0.022,1.0) 0.43
  ramp (0.067,0.046,0.031,1.0) 0.65
  ramp (0.093,0.074,0.061,1.0) 0.91
  ramp (0.116,0.099,0.083,1.0) 1.0

node SparseMoss ShaderNodeMapRange
  prop interpolation_type='SMOOTHSTEP'
  prop data_type='FLOAT'
  in From Min=0.62
  in From Max=0.80
  in To Min=0.0
  in To Max=0.48

node MossInGrooves ShaderNodeMath
  prop operation='MULTIPLY'
  in Value
  in Value

node MossTint ShaderNodeMix
  prop data_type='RGBA'
  prop factor_mode='UNIFORM'
  prop blend_type='MIX'
  in B=(0.035,0.045,0.022,1.0)

node BSDF ShaderNodeBsdfPrincipled
  prop distribution='GGX'
  in Metallic=0.0
  in Roughness=0.670
  in IOR=1.50
  in Alpha=1.0

node Output ShaderNodeOutputMaterial

link Coordinates.Object -> VerticalShape.Vector
link VerticalShape.Vector -> SlowBend.Vector
link SlowBend.Color -> SlowBendAmount.Vector
link VerticalShape.Vector -> BentCoordinates.Vector
link SlowBendAmount.Vector -> BentCoordinates.Vector
link BentCoordinates.Vector -> RaggedEdges.Vector
link RaggedEdges.Color -> RaggedAmount.Vector
link BentCoordinates.Vector -> BarkCoordinates.Vector
link RaggedAmount.Vector -> BarkCoordinates.Vector
link BarkCoordinates.Vector -> MainGrooves.Vector
link MainGrooves.Distance -> RidgeProfile.Value
link BarkCoordinates.Vector -> RidgeIdentity.Vector
link RidgeIdentity.Color -> RidgeThickness.Value
link RidgeProfile.Result -> BroadRaisedRidges.Value
link RidgeThickness.Result -> BroadRaisedRidges.Value
link BarkCoordinates.Vector -> PlateShape.Vector
link PlateShape.Vector -> PlateEdges.Vector
link PlateEdges.Distance -> PlateProfile.Value
link Coordinates.Object -> PlateZones.Vector
link PlateZones.Fac -> PlateZoneAmplitude.Value
link PlateProfile.Result -> BrokenFlakes.Value
link PlateZoneAmplitude.Result -> BrokenFlakes.Value
link BrokenFlakes.Value -> AttachedFlakes.Value
link RidgeProfile.Result -> AttachedFlakes.Value
link BroadRaisedRidges.Value -> SurfaceRelief.Value
link AttachedFlakes.Value -> SurfaceRelief.Value
link MainGrooves.Distance -> NearGrooves.Value
link PlateEdges.Distance -> NearPlateFractures.Value
link NearGrooves.Result -> FineReliefMask.Value
link NearPlateFractures.Result -> FineReliefMask.Value
link Coordinates.Object -> FibrousCoordinates.Vector
link FibrousCoordinates.Vector -> FineFibers.Vector
link FineReliefMask.Value -> FineBump.Strength
link FineFibers.Fac -> FineBump.Height
link FineBump.Normal -> RidgeBump.Normal
link SurfaceRelief.Value -> RidgeBump.Height
link BarkCoordinates.Vector -> ColorVariation.Vector
link ColorVariation.Fac -> ColorVariationAmount.Value
link BroadRaisedRidges.Value -> RidgeColorAmount.Value
link ColorVariationAmount.Value -> BroadTone.Value
link RidgeColorAmount.Value -> BroadTone.Value
link PlateProfile.Result -> PlateColorAmount.Value
link BroadTone.Value -> LayeredTone.Value
link PlateColorAmount.Value -> LayeredTone.Value
link LayeredTone.Value -> BarkPalette.Fac
link PlateZones.Fac -> SparseMoss.Value
link SparseMoss.Result -> MossInGrooves.Value
link NearGrooves.Result -> MossInGrooves.Value
link MossInGrooves.Value -> MossTint.Factor
link BarkPalette.Color -> MossTint.A
link MossTint.Result -> BSDF.Base Color
link RidgeBump.Normal -> BSDF.Normal
link BSDF.BSDF -> Output.Surface
