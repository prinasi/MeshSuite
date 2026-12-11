#pragma once
#include "Algo/Sort.h"
#include "Dom/JsonObject.h"
#include "GlobalShader.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "RHIGPUReadback.h"
#include "Runtime/Launch/Resources/Version.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

DECLARE_LOG_CATEGORY_EXTERN(LogMeshSuiteNative, Log, All);

namespace MeshSuiteNative
{
inline bool ReadJson(const FString& Path, TSharedPtr<FJsonObject>& Object)
{
    FString Text;
    if (!FFileHelper::LoadFileToString(Text, *Path) ||
        !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Object) || !Object.IsValid())
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Cannot read JSON: %s"), *Path);
        return false;
    }
    return true;
}

inline bool ReadFloatBuffer(const FString& Root, const TSharedPtr<FJsonObject>& Manifest,
                     const FString& Name, int64 Elements, TArray<uint8>& Data)
{
    const TSharedPtr<FJsonObject>* Buffers = nullptr;
    const TSharedPtr<FJsonObject>* Description = nullptr;
    if (!Manifest->TryGetObjectField(TEXT("buffers"), Buffers) ||
        !(*Buffers)->TryGetObjectField(Name, Description) ||
        (*Description)->GetStringField(TEXT("dtype")) != TEXT("float32"))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Missing float32 buffer: %s"), *Name);
        return false;
    }
    const FString File = FPaths::Combine(Root, (*Description)->GetStringField(TEXT("file")));
    if (!FFileHelper::LoadFileToArray(Data, *File) || Data.Num() != Elements * sizeof(float))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Wrong buffer size: %s; expected %lld float32 values"), *File, Elements);
        return false;
    }
    return true;
}

inline bool ReadVector(const TSharedPtr<FJsonObject>& Json, const FString& Name, FVector3f& Result)
{
    const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
    if (!Json->TryGetArrayField(Name, Values) || Values->Num() != 3) return false;
    Result = FVector3f((*Values)[0]->AsNumber(), (*Values)[1]->AsNumber(), (*Values)[2]->AsNumber());
    return !Result.ContainsNaN();
}

inline bool ReadColumns(const TSharedPtr<FJsonObject>& Json, const FString& Name, FVector4f Columns[4])
{
    const TArray<TSharedPtr<FJsonValue>>* Rows = nullptr;
    if (!Json->TryGetArrayField(Name, Rows) || Rows->Num() != 4) return false;
    for (int32 Row = 0; Row < 4; ++Row)
    {
        const TArray<TSharedPtr<FJsonValue>>* Cells = nullptr;
        if (!(*Rows)[Row]->TryGetArray(Cells) || Cells->Num() != 4) return false;
        for (int32 Column = 0; Column < 4; ++Column)
        {
            const float Value = (*Cells)[Column]->AsNumber();
            if (!FMath::IsFinite(Value)) return false;
            Columns[Column][Row] = Value;
        }
    }
    return true;
}

inline FRDGBufferSRVRef UploadFloats(FRDGBuilder& Graph, const TCHAR* Name, const TArray<uint8>& Data)
{
    // Degree-zero assets have no residual coefficients. Supply one unused float.
    const float Zero = 0;
    FRDGBufferRef Buffer = CreateStructuredBuffer(Graph, Name, sizeof(float),
        FMath::Max(1, Data.Num() / int32(sizeof(float))),
        Data.IsEmpty() ? static_cast<const void*>(&Zero) : Data.GetData(),
        Data.IsEmpty() ? sizeof(float) : Data.Num());
    return Graph.CreateSRV(Buffer);
}

inline void SubmitMeshSuiteWorkAndWait(FRHICommandListImmediate& Commands)
{
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4
    Commands.BlockUntilGPUIdle();
#else
    Commands.SubmitAndBlockUntilGPUIdle();
#endif
}

inline bool ReadbackBuffer(FRHICommandListImmediate& Commands, FRDGBuilder& Graph,
                    FRDGBufferRef Buffer, uint32 Bytes, TArray<uint8>& Data)
{
    FRHIGPUBufferReadback Readback(TEXT("MeshSuiteReadback"));
    AddEnqueueCopyPass(Graph, &Readback, Buffer, Bytes);
    Graph.Execute();
    SubmitMeshSuiteWorkAndWait(Commands);
    if (!Readback.IsReady())
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("GPU readback did not become ready"));
        return false;
    }
    void* Memory = Readback.Lock(Bytes);
    if (!Memory) return false;
    Data.SetNumUninitialized(Bytes);
    FMemory::Memcpy(Data.GetData(), Memory, Bytes);
    Readback.Unlock();
    return true;
}

struct FTileEntry
{
    uint64 Key;
    uint32 Triangle;
};

}
