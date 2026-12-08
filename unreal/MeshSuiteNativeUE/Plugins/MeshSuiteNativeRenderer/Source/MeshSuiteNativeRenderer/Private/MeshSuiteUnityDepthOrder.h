#pragma once

namespace MeshSuiteUnityDepth
{
struct FFaceDepth
{
    float Depth;
    unsigned int Face;
};

inline void SwapFaces(FFaceDepth& A, FFaceDepth& B)
{
    const FFaceDepth Saved = A;
    A = B;
    B = Saved;
}

inline void OrderPair(FFaceDepth& A, FFaceDepth& B)
{
    if (A.Depth > B.Depth)
        SwapFaces(A, B);
}

inline void SiftDown(FFaceDepth* Faces, int Root, int Count)
{
    const FFaceDepth Saved = Faces[Root - 1];
    while (Root <= Count / 2)
    {
        int Child = Root * 2;
        if (Child < Count && Faces[Child - 1].Depth < Faces[Child].Depth)
            ++Child;
        if (Saved.Depth >= Faces[Child - 1].Depth)
            break;
        Faces[Root - 1] = Faces[Child - 1];
        Root = Child;
    }
    Faces[Root - 1] = Saved;
}

inline int Partition(FFaceDepth* Faces, int Count)
{
    const int End = Count - 1;
    const int Middle = End / 2;
    OrderPair(Faces[0], Faces[Middle]);
    OrderPair(Faces[0], Faces[End]);
    OrderPair(Faces[Middle], Faces[End]);
    const float Pivot = Faces[Middle].Depth;
    SwapFaces(Faces[Middle], Faces[End - 1]);
    int Left = 0, Right = End - 1;
    while (Left < Right)
    {
        do { ++Left; } while (Faces[Left].Depth < Pivot);
        do { --Right; } while (Faces[Right].Depth > Pivot);
        if (Left >= Right)
            break;
        SwapFaces(Faces[Left], Faces[Right]);
    }
    SwapFaces(Faces[Left], Faces[End - 1]);
    return Left;
}

// Unity calls Array.Sort(triangleDepths, triangleOrder) in MethodSpecificSplatRenderer.cs
// and TriangleSplattingTriAssetRenderer.cs under unity/Assets/MeshSuite/Scripts/.
// The UE introsort targets that ordering because equal-depth splats can blend differently.
// Array.Sort algorithm: https://learn.microsoft.com/dotnet/api/system.array.sort
inline void SortPartitions(FFaceDepth* Faces, int Count, int DepthLimit)
{
    while (Count > 16 && DepthLimit > 0)
    {
        const int Pivot = Partition(Faces, Count);
        --DepthLimit;
        SortPartitions(Faces + Pivot + 1, Count - Pivot - 1, DepthLimit);
        Count = Pivot;
    }
    if (Count < 2)
        return;
    if (Count == 2 || Count == 3)
    {
        OrderPair(Faces[0], Faces[1]);
        if (Count == 3)
        {
            OrderPair(Faces[0], Faces[2]);
            OrderPair(Faces[1], Faces[2]);
        }
    }
    else if (Count <= 16)
    {
        for (int I = 1; I < Count; ++I)
        {
            const FFaceDepth Next = Faces[I];
            int J = I;
            for (; J > 0 && Next.Depth < Faces[J - 1].Depth; --J)
                Faces[J] = Faces[J - 1];
            Faces[J] = Next;
        }
    }
    else
    {
        for (int I = Count / 2; I > 0; --I)
            SiftDown(Faces, I, Count);
        for (int I = Count - 1; I > 0; --I)
        {
            SwapFaces(Faces[0], Faces[I]);
            SiftDown(Faces, 1, I);
        }
    }
}

inline void SortFaces(FFaceDepth* Faces, int Count)
{
    int DepthLimit = 0;
    for (int Remaining = Count; Remaining > 0; Remaining /= 2)
        DepthLimit += 2;
    SortPartitions(Faces, Count, DepthLimit);
}
}
