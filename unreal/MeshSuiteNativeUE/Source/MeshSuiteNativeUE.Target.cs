using UnrealBuildTool;
using System.Collections.Generic;

public class MeshSuiteNativeUETarget : TargetRules
{
    public MeshSuiteNativeUETarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        ExtraModuleNames.Add("MeshSuiteNativeUE");
    }
}
