using UnrealBuildTool;
using System.Collections.Generic;

public class MeshSuiteNativeUEEditorTarget : TargetRules
{
    public MeshSuiteNativeUEEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        ExtraModuleNames.Add("MeshSuiteNativeUE");
    }
}
