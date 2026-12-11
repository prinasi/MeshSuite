#pragma once

#include "RHICommandList.h"
#include "RenderGraphResources.h"

class FJsonObject;

using FContinuousSplatDraw = TFunction<bool(FRHICommandListImmediate&, int32, FIntPoint,
    const FVector3f&, const FVector4f*, const FVector4f*, const FVector3f&, TRefCountPtr<FRDGPooledBuffer>&)>;

bool LoadContinuousTriangle(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Degree, int32 Coefficients, FContinuousSplatDraw& Draw);
bool LoadContinuousD2TS(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Degree, int32 Coefficients,
    const TArray<TSharedPtr<FJsonObject>>& References, FContinuousSplatDraw& Draw);
bool LoadContinuousDiffSoup(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, const TArray<TSharedPtr<FJsonObject>>& References, FContinuousSplatDraw& Draw);

class FRDGBuilder;
struct FUnityRasterTargets
{
    FRDGTextureRef Color;
    FRDGTextureRef Resolve;
    FRDGTextureRef Depth;
};
using FUnityRasterDraw = TFunction<void(FRDGBuilder&, const FUnityRasterTargets&, const FVector3f&,
    const FVector3f&, const FVector4f*, FIntPoint&)>;
bool LoadUnityDiffSoup(const FString& ManifestPath, const TSharedPtr<FJsonObject>& Manifest,
    int32 Count, int32 Vertices, const TArray<TSharedPtr<FJsonObject>>& References, FUnityRasterDraw& Draw);
