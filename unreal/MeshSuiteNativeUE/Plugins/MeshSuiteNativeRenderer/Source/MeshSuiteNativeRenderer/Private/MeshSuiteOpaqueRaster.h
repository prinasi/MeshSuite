#pragma once

#include "CommonRenderResources.h"
#include "MeshSuiteNativeBenchmark.h"
#include "PipelineStateCache.h"
#include "RenderTargetPool.h"
#include "RHIStaticStates.h"

enum class EMeshSuiteRasterMode
{
    Opaque,
    TriangleBlend,
    D2TSBlend,
    Resolve
};

struct FMeshSuiteRasterVertexStreams
{
    FVertexDeclarationRHIRef Declaration;
    FBufferRHIRef Position;
    FBufferRHIRef Attribute;
};

template<typename FPass, typename FVertex, typename FPixel>
static void AddOpaqueRasterPass(FRDGBuilder& Graph, FPass* Pass, FRDGTextureRef Color, FRDGTextureRef Depth,
    int32 Count, TShaderMapRef<FVertex> VS, TShaderMapRef<FPixel> PS,
    const typename FPixel::FParameters* PixelParameters = nullptr, FRDGTextureRef Resolved = nullptr,
    FRHIBuffer* HardwareIndices = nullptr, uint32 VertexCount = 0, FIntPoint* ActualSamples = nullptr,
    EMeshSuiteRasterMode Mode = EMeshSuiteRasterMode::Opaque,
    const FMeshSuiteRasterVertexStreams* VertexStreams = nullptr)
{
    Pass->RenderTargets[0] = Resolved ? FRenderTargetBinding(Color, Resolved, ERenderTargetLoadAction::EClear) :
        FRenderTargetBinding(Color, ERenderTargetLoadAction::EClear);
    Pass->RenderTargets.DepthStencil = FDepthStencilBinding(Depth, ERenderTargetLoadAction::EClear,
        ERenderTargetLoadAction::ENoAction, FExclusiveDepthStencil::DepthWrite_StencilNop);
    const FIntPoint Extent = Color->Desc.Extent;
    Graph.AddPass(RDG_EVENT_NAME("MeshSuiteOpaqueDraw"), Pass, ERDGPassFlags::Raster,
        [Pass, VS, PS, PixelParameters, Count, Extent, HardwareIndices, VertexCount, Color, Depth, ActualSamples, Mode, VertexStreams]
        (FRHICommandList& Commands)
        {
            if (ActualSamples)
            {
                *ActualSamples = FIntPoint(Color->GetRHI()->GetDesc().NumSamples, Depth->GetRHI()->GetDesc().NumSamples);
                if (*ActualSamples != FIntPoint(2, 2) || Color->GetRHI()->GetDesc().Format != Color->Desc.Format ||
                    Depth->GetRHI()->GetDesc().Format != PF_DepthStencil)
                {
                    *ActualSamples = FIntPoint::ZeroValue;
                    return;
                }
            }
            FGraphicsPipelineStateInitializer Pipeline;
            Commands.ApplyCachedRenderTargets(Pipeline);
            Pipeline.PrimitiveType = PT_TriangleList;
            Pipeline.BlendState = TStaticBlendState<>::GetRHI();
            Pipeline.RasterizerState = TStaticRasterizerState<FM_Solid, CM_None>::GetRHI();
            Pipeline.DepthStencilState = TStaticDepthStencilState<true, CF_GreaterEqual>::GetRHI();
            if (Mode != EMeshSuiteRasterMode::Opaque)
            {
                Pipeline.DepthStencilState = Mode == EMeshSuiteRasterMode::D2TSBlend ?
                    TStaticDepthStencilState<false, CF_GreaterEqual>::GetRHI() :
                    TStaticDepthStencilState<false, CF_Always>::GetRHI();
                if (Mode != EMeshSuiteRasterMode::Resolve)
                    Pipeline.BlendState = TStaticBlendState<CW_RGBA, BO_Add, BF_InverseDestAlpha, BF_One,
                        BO_Add, BF_InverseDestAlpha, BF_One>::GetRHI();
            }
            Pipeline.BoundShaderState.VertexDeclarationRHI = VertexStreams ?
                VertexStreams->Declaration : GEmptyVertexDeclaration.VertexDeclarationRHI;
            Pipeline.BoundShaderState.VertexShaderRHI = VS.GetVertexShader();
            Pipeline.BoundShaderState.PixelShaderRHI = PS.GetPixelShader();
            SetGraphicsPipelineState(Commands, Pipeline, 0);
            Commands.SetViewport(0, 0, 0, Extent.X, Extent.Y, 1);
            SetShaderParameters(Commands, VS, VS.GetVertexShader(), Pass->Vertex);
            if (PixelParameters)
                SetShaderParameters(Commands, PS, PS.GetPixelShader(), *PixelParameters);
            Commands.SetStreamSource(0, VertexStreams ? VertexStreams->Position.GetReference() : nullptr, 0);
            if (VertexStreams)
                Commands.SetStreamSource(1, VertexStreams->Attribute, 0);
            if (HardwareIndices)
                Commands.DrawIndexedPrimitive(HardwareIndices, 0, 0, VertexCount, 0, Count, 1);
            else
                Commands.DrawPrimitive(0, Count, 1);
        });
}

using FOpaqueAreaResolve = FRDGTextureRef (*)(FRDGBuilder&, FRDGTextureRef, FIntPoint);

static void AddOpaqueRasterFrame(FRDGBuilder& Graph, FIntPoint OutputExtent, const FVector3f& Background,
    TFunctionRef<void(FRDGBuilder&, FRDGTextureRef, FRDGTextureRef)> AddDraw,
    TRefCountPtr<IPooledRenderTarget>& Output, FOpaqueAreaResolve Resolve4x)
{
    const FIntPoint Extent = Resolve4x ? OutputExtent * 4 : OutputExtent;
    const EPixelFormat Format = Resolve4x ? PF_A32B32G32R32F : PF_R8G8B8A8;
    const FLinearColor Clear(Background.X, Background.Y, Background.Z, 0);
    auto Color = Graph.CreateTexture(FRDGTextureDesc::Create2D(Extent, Format,
        FClearValueBinding(Clear), TexCreate_RenderTargetable | TexCreate_ShaderResource),
        TEXT("MeshSuiteOpaqueColor"));
    auto Depth = Graph.CreateTexture(FRDGTextureDesc::Create2D(Extent, PF_DepthStencil,
        FClearValueBinding::DepthFar, TexCreate_DepthStencilTargetable), TEXT("MeshSuiteOpaqueDepth"));
    AddDraw(Graph, Color, Depth);
    Graph.QueueTextureExtraction(Resolve4x ? Resolve4x(Graph, Color, OutputExtent) : Color, &Output);
}

static int32 RenderOpaqueRasterView(const FString& Output, const TSharedPtr<FJsonObject>& Reference,
    int32 Count, int32 Width, int32 Height, const FVector3f& Background,
    TFunctionRef<void(FRDGBuilder&, FRDGTextureRef, FRDGTextureRef)> AddDraw,
    FOpaqueAreaResolve Resolve4x = nullptr)
{
    using namespace MeshSuiteNative;
    TRefCountPtr<IPooledRenderTarget> ColorGPU;
    BeginNativeFrame();
    BeginNativeSort();
    EndNativeSort();
    ENQUEUE_RENDER_COMMAND(MeshSuiteOpaqueDraw)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FNativeGpuTimer Timer(Graph);
        AddOpaqueRasterFrame(Graph, FIntPoint(Width, Height), Background, AddDraw, ColorGPU, Resolve4x);
        Timer.End(Graph);
        Graph.Execute();
        Commands.SubmitAndBlockUntilGPUIdle();
        Timer.Resolve(Commands);
    });
    FlushRenderingCommands();
    if (!ColorGPU.IsValid()) return 1;
    EndNativeFrame();
    if (GNativeBenchmark && !GSaveBenchmarkImage) return 0;

    TArray<uint8> Image;
    ENQUEUE_RENDER_COMMAND(MeshSuiteOpaqueReadback)([&](FRHICommandListImmediate& Commands)
    {
        FRDGBuilder Graph(Commands);
        FRHIGPUTextureReadback Readback(TEXT("MeshSuiteOpaqueColorReadback"));
        AddEnqueueCopyPass(Graph, &Readback, Graph.RegisterExternalTexture(ColorGPU));
        Graph.Execute();
        Commands.SubmitAndBlockUntilGPUIdle();
        if (!Readback.IsReady()) return;
        int32 Pitch = 0, BufferHeight = 0;
        const auto* Pixels = static_cast<const uint8*>(Readback.Lock(Pitch, &BufferHeight));
        if (!Pixels) return;
        if (Pitch >= Width && BufferHeight >= Height)
        {
            Image.SetNumUninitialized(Width * Height * 16);
            if (Resolve4x)
            {
                for (int32 Y = 0; Y < Height; ++Y)
                    FMemory::Memcpy(Image.GetData() + int64(Y) * Width * 16,
                        Pixels + int64(Y) * Pitch * 16, int64(Width) * 16);
            }
            else
            {
                float* RGBA = reinterpret_cast<float*>(Image.GetData());
                for (int32 Y = 0; Y < Height; ++Y)
                {
                    const uint8* Row = Pixels + int64(Y) * Pitch * 4;
                    for (int32 X = 0; X < Width * 4; ++X)
                        RGBA[int64(Y) * Width * 4 + X] = Row[X] * (1.0f / 255.0f);
                }
            }
        }
        Readback.Unlock();
    });
    FlushRenderingCommands();
    if (Image.IsEmpty() || !IFileManager::Get().MakeDirectory(*Output, true) ||
        !FFileHelper::SaveArrayToFile(Image, *FPaths::Combine(Output, TEXT("ue_rgba.f32")))) return 1;

    auto Report = MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("method"), Reference->GetStringField(TEXT("method")));
    Report->SetStringField(TEXT("view"), Reference->GetStringField(TEXT("view")));
    Report->SetStringField(TEXT("checkpoint_sha256"), Reference->GetStringField(TEXT("checkpoint_sha256")));
    Report->SetStringField(TEXT("render_path"), Resolve4x ? TEXT("mesh_centroid_4x") : TEXT("opaque_zbuffer"));
    Report->SetStringField(TEXT("output_layout"), Resolve4x ? TEXT("little-endian float32 HWC RGBA") :
        TEXT("linear RGBA8 expanded to little-endian float32 HWC RGBA"));
    Report->SetNumberField(TEXT("triangle_count"), Count);
    Report->SetNumberField(TEXT("width"), Width);
    Report->SetNumberField(TEXT("height"), Height);
    Report->SetNumberField(TEXT("render_scaling"), Resolve4x ? 4 : 1);
    FString Text;
    FJsonSerializer::Serialize(Report, TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text, *FPaths::Combine(Output, TEXT("render_result.json")),
        FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM) ? 0 : 1;
}
