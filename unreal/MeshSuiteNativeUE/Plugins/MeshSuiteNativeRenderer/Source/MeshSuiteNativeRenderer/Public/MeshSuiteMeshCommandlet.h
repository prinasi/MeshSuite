#pragma once

#include "Commandlets/Commandlet.h"
#include "MeshSuiteMeshCommandlet.generated.h"

UCLASS()
class UMeshSuiteMeshCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    UMeshSuiteMeshCommandlet();
    virtual int32 Main(const FString& Params) override;
};
