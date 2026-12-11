using UnrealBuildTool;

public class MeshSuiteNativeRenderer : ModuleRules
{
    public MeshSuiteNativeRenderer(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
        PrivateDependencyModuleNames.AddRange(new[] {
            "Projects", "Json", "ImageWrapper", "RenderCore", "RHI", "Renderer"
        });
    }
}
