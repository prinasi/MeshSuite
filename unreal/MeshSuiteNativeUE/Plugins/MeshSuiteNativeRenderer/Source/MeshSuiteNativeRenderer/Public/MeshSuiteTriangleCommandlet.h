#pragma once

#include "Commandlets/Commandlet.h"
#include "MeshSuiteTriangleCommandlet.generated.h"

UCLASS()
class UMeshSuiteTriangleCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    UMeshSuiteTriangleCommandlet();
    virtual int32 Main(const FString& Params) override;
};
