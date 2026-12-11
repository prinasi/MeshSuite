#include "MeshSuiteOpaqueSH.h"

IMPLEMENT_GLOBAL_SHADER(FMeshTerminalSolidVS, "/MeshSuiteNative/MeshSplatting.usf", "TerminalSolidVS", SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FMeshTerminalSolidPS, "/MeshSuiteNative/MeshSplatting.usf", "TerminalSolidPS", SF_Pixel);
IMPLEMENT_GLOBAL_SHADER(FMeshTerminalResolveCS, "/MeshSuiteNative/MeshSplatting.usf", "ResolveTerminalImage", SF_Compute);
