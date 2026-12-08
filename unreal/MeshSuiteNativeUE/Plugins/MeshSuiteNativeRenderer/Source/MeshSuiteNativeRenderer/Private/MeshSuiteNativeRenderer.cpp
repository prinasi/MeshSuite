#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Misc/Parse.h"
#include "Modules/ModuleManager.h"
#include "ShaderCore.h"

void StartMeshSuiteContinuous();

class FMeshSuiteNativeRendererModule : public IModuleInterface
{
public:
    virtual void StartupModule() override
    {
        const auto Plugin = IPluginManager::Get().FindPlugin(TEXT("MeshSuiteNativeRenderer"));
        check(Plugin.IsValid());
        AddShaderSourceDirectoryMapping(
            TEXT("/MeshSuiteNative"),
            FPaths::Combine(Plugin->GetBaseDir(), TEXT("Shaders")));
        if (FParse::Param(FCommandLine::Get(), TEXT("MeshSuiteContinuous")))
            FCoreDelegates::GetOnPostEngineInit().AddStatic(&StartMeshSuiteContinuous);
    }
};

IMPLEMENT_MODULE(FMeshSuiteNativeRendererModule, MeshSuiteNativeRenderer);
