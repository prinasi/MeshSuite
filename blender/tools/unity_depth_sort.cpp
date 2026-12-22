#include <new>

#include "MeshSuiteUnityDepthOrder.h"

#if defined(_WIN32)
#define MESHSUITE_EXPORT __declspec(dllexport)
#else
#define MESHSUITE_EXPORT __attribute__((visibility("default")))
#endif

// Blender's premultiplied-over draw uses the reverse of Unity/UE's
// premultiplied-under order, including the order of equal-depth faces.
extern "C" MESHSUITE_EXPORT int mesh_suite_draw_order(
    const float* depths, int* reverse_order, int count)
{
    if (count < 1 || !depths || !reverse_order)
        return 1;

    auto* faces = new (std::nothrow) MeshSuiteUnityDepth::FFaceDepth[count];
    if (!faces)
        return 2;
    for (int i = 0; i < count; ++i)
        faces[i] = {depths[i], static_cast<unsigned int>(i)};
    MeshSuiteUnityDepth::SortFaces(faces, count);
    for (int i = 0; i < count; ++i)
        reverse_order[i] = static_cast<int>(faces[count - 1 - i].Face);
    delete[] faces;
    return 0;
}
