#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Misc/Parse.h"
#include "Modules/ModuleManager.h"
#include "Runtime/Launch/Resources/Version.h"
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
        {
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4
            FCoreDelegates::OnPostEngineInit.AddStatic(&StartMeshSuiteContinuous);
#else
            FCoreDelegates::GetOnPostEngineInit().AddStatic(&StartMeshSuiteContinuous);
#endif
        }
    }
};

IMPLEMENT_MODULE(FMeshSuiteNativeRendererModule, MeshSuiteNativeRenderer);
