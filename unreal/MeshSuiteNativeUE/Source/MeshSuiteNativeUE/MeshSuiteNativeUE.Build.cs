using UnrealBuildTool;

public class MeshSuiteNativeUE : ModuleRules
{
    public MeshSuiteNativeUE(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
    }
}
