#pragma once
#include "Commandlets/Commandlet.h"
#include "MeshSuiteDiffSoupCommandlet.generated.h"

UCLASS()
class UMeshSuiteDiffSoupCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    UMeshSuiteDiffSoupCommandlet();
    virtual int32 Main(const FString& Params) override;
};
