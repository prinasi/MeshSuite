#pragma once

#include "Commandlets/Commandlet.h"
#include "MeshSuiteD2TSCommandlet.generated.h"

UCLASS()
class UMeshSuiteD2TSCommandlet : public UCommandlet
{
    GENERATED_BODY()

public:
    UMeshSuiteD2TSCommandlet();
    virtual int32 Main(const FString& Params) override;
};
