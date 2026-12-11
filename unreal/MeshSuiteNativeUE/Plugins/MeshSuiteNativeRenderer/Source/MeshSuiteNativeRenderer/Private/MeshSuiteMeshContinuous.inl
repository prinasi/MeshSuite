#include "Algo/AllOf.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "HAL/IConsoleManager.h"
#include "Misc/App.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Misc/ScopeExit.h"
#include "Templates/Atomic.h"
#include "UnrealClient.h"

#include "MeshSuiteContinuousTriangle.h"
#include "MeshSuiteStandardContinuousRaster.inl"
#include "MeshSuiteUnitySplats.inl"

namespace
{
constexpr int32 ContinuousQueueLimit = 2;

struct FContinuousView
{
    FString Name;
    FVector4f Projection[4];
    FVector4f Transform[4];
    FVector3f Camera = FVector3f::ZeroVector;
    FVector3f Forward = FVector3f::ZeroVector;
    FVector3f Background;
};

struct FContinuousFrame
{
    FGPUFenceRHIRef Fence;
    TRefCountPtr<IPooledRenderTarget> Image;
    TRefCountPtr<FRDGPooledBuffer> BufferImage;
    FIntPoint ActualSamples = FIntPoint::ZeroValue;
    bool bRendered = true;
    TAtomic<bool> bRecorded{false};
};

class FContinuousRenderRun
{
    using FFramePtr = TSharedPtr<FContinuousFrame, ESPMode::ThreadSafe>;
public:
    bool Initialize(const FString& JobPath)
    {
        TSharedPtr<FJsonObject> Job, Manifest;
        const TArray<TSharedPtr<FJsonValue>>* References = nullptr;
        const TArray<TSharedPtr<FJsonValue>>* UnityCameras = nullptr;
        FString ManifestPath, StandardJobPath;
        if (!ReadJson(JobPath, Job) ||
            !Job->TryGetStringField(TEXT("manifest"), ManifestPath) ||
            !Job->TryGetStringField(TEXT("output"), Output) ||
            !Job->TryGetNumberField(TEXT("warmup"), Warmup) || Warmup < 1 || Warmup > 100 ||
            !Job->TryGetNumberField(TEXT("iterations"), Iterations) || Iterations < 1 || Iterations > 1000 ||
            !Job->TryGetArrayField(TEXT("references"), References) || References->IsEmpty() ||
            !ReadJson(ManifestPath, Manifest))
            return false;

        Method = Manifest->GetStringField(TEXT("method"));
        const bool bD2TS = Method == TEXT("2dts");
        const bool bDiffSoup = Method == TEXT("diffsoup");
        const bool bTriangleSoup = bD2TS || Method == TEXT("triangle-splatting");
        if (!bTriangleSoup && !bDiffSoup && Method != TEXT("mesh-splatting"))
            return false;
        const auto Rendering = Manifest->GetObjectField(TEXT("rendering"));
        Checkpoint = Manifest->GetObjectField(TEXT("source"))->GetStringField(TEXT("checkpoint_sha256"));
        bStandard = Job->TryGetStringField(TEXT("standard_job"), StandardJobPath);
        const bool bLegacyUnityDiffSoup = Job->TryGetArrayField(TEXT("unity_diffsoup_cameras"), UnityCameras);
        const bool bUnityCustom = bLegacyUnityDiffSoup || Job->TryGetArrayField(TEXT("unity_cameras"), UnityCameras);
        Job->TryGetBoolField(TEXT("capture_quality"), bCaptureQuality);
        Job->TryGetBoolField(TEXT("unity_protocol"), bUnityProtocol);
        Job->TryGetBoolField(TEXT("engine_managed_timing"), bEngineManagedTiming);
        bViewportFrameClock = bEngineManagedTiming && !FParse::Param(FCommandLine::Get(), TEXT("RenderOffscreen"));
        bool bStandard8BitTarget = false;
        Job->TryGetBoolField(TEXT("standard_8bit_target"), bStandard8BitTarget);
        if ((bUnityCustom && (bStandard || UnityCameras->Num() != References->Num())) ||
            (bLegacyUnityDiffSoup && !bDiffSoup) ||
            (bUnityProtocol && !(bUnityCustom || bStandard)) ||
            (bCaptureQuality && !(bUnityCustom || bStandard)) ||
            (!bCaptureQuality && References->Num() != 3) ||
            (bStandard8BitTarget && (!bStandard || bCaptureQuality)) ||
            (bEngineManagedTiming && (!bUnityProtocol || bCaptureQuality)))
            return false;
        if (bUnityProtocol)
        {
            const ERHIInterfaceType RHI = RHIGetInterfaceType();
            const FPixelFormatInfo& Depth = GPixelFormats[PF_DepthStencil];
            // Vulkan can select a fallback format while setting the RHI's 24-bit flag.
            constexpr uint32 VulkanD24UnormS8Uint = 129; // VK_FORMAT_D24_UNORM_S8_UINT in vulkan_core.h.
            const bool bD24 = Depth.bIs24BitUnormDepthStencil &&
                (RHI == ERHIInterfaceType::D3D12 ||
                 (RHI == ERHIInterfaceType::Vulkan && Depth.PlatformFormat == VulkanD24UnormS8Uint));
            if (!bD24)
            {
                UE_LOG(LogMeshSuiteNative, Error,
                    TEXT("The deployment requires D24_UNORM_S8_UINT on D3D12 or Vulkan (RHI: %s, depth format: %u)"),
                    GDynamicRHI->GetName(), Depth.PlatformFormat);
                return false;
            }
        }
        bOutputRGBA8 = bStandard8BitTarget || (bUnityCustom && !bCaptureQuality);
        Count = Rendering->GetIntegerField(TEXT("primitive_count"));
        if (Count <= 0 || Count > MAX_int32/12)
            return false;
        const auto Buffers = Manifest->GetObjectField(TEXT("buffers"));
        const auto PositionShape = Buffers->GetObjectField(TEXT("positions"))->GetArrayField(TEXT("shape"));
        if (PositionShape.Num() != 2 || PositionShape[1]->AsNumber() != 3)
            return false;
        const int32 Vertices = int32(PositionShape[0]->AsNumber());
        if (Vertices <= 0 || (bTriangleSoup && Vertices != Count * 3) ||
            (Method == TEXT("mesh-splatting") && Vertices != Rendering->GetIntegerField(TEXT("source_vertex_count"))))
            return false;
        if (bDiffSoup)
            Coefficients = 1;
        else
        {
            const auto RestShape = Buffers->GetObjectField(TEXT("sh_rest"))->GetArrayField(TEXT("shape"));
            if (RestShape.Num() != 3)
                return false;
            Coefficients = int32(RestShape[1]->AsNumber()) + 1;
            if (Coefficients < 1 || Coefficients > 16)
                return false;
        }

        TArray<TSharedPtr<FJsonObject>> SplatReferences;
        for (const auto& Source : *References)
        {
            TSharedPtr<FJsonObject> Ref;
            if (!ReadJson(Source->AsString(), Ref))
                return false;
            const FIntPoint Size(Ref->GetIntegerField(TEXT("width")), Ref->GetIntegerField(TEXT("height")));
            const int32 SH = bDiffSoup ? 0 : Ref->GetIntegerField(TEXT("active_sh_degree"));
            if (Ref->GetStringField(TEXT("method")) != Method ||
                Ref->GetStringField(TEXT("checkpoint_sha256")) != Checkpoint ||
                Ref->GetIntegerField(TEXT("triangle_count")) != Count ||
                Size.X <= 0 || Size.Y <= 0 || Size.X > 4096 || Size.Y > 4096 || SH < 0 || SH > 3 ||
                (SH + 1)*(SH + 1) > Coefficients || (!Views.IsEmpty() && (Size != Extent || SH != Degree)))
                return false;
            if (Method == TEXT("mesh-splatting"))
            {
                const auto Native = Ref->GetObjectField(TEXT("native_runtime"));
                const double Sigma = Native->GetNumberField(TEXT("sigma"));
                if (Native->GetIntegerField(TEXT("render_scaling")) != 4 ||
                    Native->GetNumberField(TEXT("opacity_floor")) < 0.999 || !(Sigma > 0 && Sigma <= 1e-3))
                    return false;
            }
            auto& View = Views.AddDefaulted_GetRef();
            View.Name = Ref->GetStringField(TEXT("view"));
            if (View.Name.IsEmpty() || View.Name != FPaths::GetCleanFilename(View.Name) ||
                !ReadVector(Ref, TEXT("background_rgb"), View.Background))
                return false;
            if (bDiffSoup)
            {
                if (!ReadColumns(Ref, TEXT("mvp"), View.Projection) ||
                    !ReadColumns(Ref, TEXT("mvp_inverse"), View.Transform))
                    return false;
            }
            else if (!ReadColumns(Ref, bD2TS ? TEXT("projection_matrix") : TEXT("full_proj_transform"), View.Projection) ||
                (bTriangleSoup && !ReadColumns(Ref, TEXT("world_view_transform"), View.Transform)) ||
                !ReadVector(Ref, TEXT("camera_center"), View.Camera))
                return false;
            Extent = Size;
            Degree = SH;
            if ((bD2TS || bDiffSoup) && !bStandard)
                SplatReferences.Add(Ref);
        }
        const FString Asset = FPaths::GetPath(ManifestPath);
        if (bUnityCustom)
        {
            if (!ApplyClipRows(*UnityCameras, true, bTriangleSoup))
                return false;
            const EUnitySplatGeometry Geometry = bD2TS ? EUnitySplatGeometry::D2TS :
                (bTriangleSoup ? EUnitySplatGeometry::Triangle : EUnitySplatGeometry::Mesh);
            const bool bLoaded = bDiffSoup ?
                LoadUnityDiffSoup(ManifestPath, Manifest, Count, Vertices, SplatReferences, UnityRaster) :
                LoadUnitySplats(ManifestPath, Manifest, Count, Vertices, Degree, Coefficients, Geometry, UnityRaster);
            if (!bLoaded)
                return false;
        }
        else if (bDiffSoup)
        {
            const bool bLoaded = bStandard ? LoadStandardJob(StandardJobPath, Vertices) :
                LoadContinuousDiffSoup(ManifestPath, Manifest, Count, Vertices, SplatReferences, SplatDraw);
            if (!bLoaded)
                return false;
        }
        else if (bTriangleSoup && !bStandard)
        {
            const bool bLoaded = bD2TS ?
                LoadContinuousD2TS(ManifestPath, Manifest, Count, Degree, Coefficients, SplatReferences, SplatDraw) :
                LoadContinuousTriangle(ManifestPath, Manifest, Count, Degree, Coefficients, SplatDraw);
            if (!bLoaded)
                return false;
        }
        else
        {
            if (!LoadMeshGeometry(Asset, Manifest, Vertices))
                return false;
            if (bStandard ? !LoadStandardJob(StandardJobPath, Vertices) :
                (!ReadFloatBuffer(Asset, Manifest, TEXT("sh_dc"), int64(Vertices)*3, Weights.ShDC) ||
                 !ReadFloatBuffer(Asset, Manifest, TEXT("sh_rest"), int64(Vertices)*(Coefficients-1)*3, Weights.ShRest)))
                return false;
        }

        Samples.Reserve(Iterations);
        Pending.Reserve(UsesBoundedQueue() ? ContinuousQueueLimit : Warmup + Iterations);
        GNativeResidentBuffers = true;
        GEngine->bSmoothFrameRate = false;
        GEngine->bUseFixedFrameRate = false;
        IConsoleManager::Get().FindConsoleVariable(TEXT("r.VSync"))->Set(0, ECVF_SetByCode);
        IConsoleManager::Get().FindConsoleVariable(TEXT("t.MaxFPS"))->Set(0.0f, ECVF_SetByCode);
        return !FPaths::DirectoryExists(Output) && IFileManager::Get().MakeDirectory(*Output, true);
    }

    bool UsesViewportFrameClock() const
    {
        return bViewportFrameClock;
    }

    void Tick(FViewport* Viewport = nullptr)
    {
        if (bDone)
            return;
        if (bViewportFrameClock && !Viewport)
            return Stop(false, TEXT("FPS window lost its game viewport"));
        // The offscreen engine tick can outrun GPU execution. Retire the
        // oldest GPU frame before sampling the next interval when at capacity.
        if (UsesBoundedQueue() && Pending.Num() >= ContinuousQueueLimit && !FinishOldest())
            return Stop(false, TEXT("GPU completion or 2x MSAA validation failed"));

        const double Now = FPlatformTime::Seconds();
        const double FrameStart = Viewport ? FApp::GetCurrentTime() : Now;
        if (Submitted > Warmup)
        {
            if (Viewport && Viewport->GetSizeXY() != Extent)
                return Stop(false, TEXT("FPS window viewport does not match the evaluation resolution"));
            Samples.Add(MakeShared<FJsonValueNumber>((FrameStart - PreviousFrameStart) * 1000.0));
            TimedWallMs += (Now - Previous) * 1000.0;
        }
        PreviousFrameStart = FrameStart;
        Previous = Now;

        if (Submitted == Warmup + Iterations)
        {
            if (!UsesBoundedQueue())
            {
                // The final GPU fence covers all preceding draws. Wait only
                // after recording the last frame interval, at the view boundary.
                if (!WaitForFrame(Last) || !Algo::AllOf(Pending, [this](const FFramePtr& Frame) { return IsRendered(Frame); }))
                    return Stop(false, TEXT("GPU completion or 2x MSAA validation failed"));
                Completed = Pending.Num();
                Pending.Reset();
            }
            else
            {
                while (!Pending.IsEmpty())
                    if (!FinishOldest())
                        return Stop(false, TEXT("Could not drain submitted GPU frames"));
            }
            const double DrainMs = (FPlatformTime::Seconds() - Now) * 1000.0;
            if (Completed != Submitted || Samples.Num() != Iterations ||
                ((bCaptureQuality || !bUnityProtocol) && !SaveValidationImage()))
                return Stop(false, TEXT("Frame counts or validation image check failed"));

            const auto View = MakeShared<FJsonObject>();
            View->SetStringField(TEXT("view"), Views[ViewIndex].Name);
            View->SetNumberField(TEXT("submitted_frames"), Submitted);
            View->SetNumberField(TEXT("gpu_completed_frames"), Completed);
            if (bUnityProtocol)
            {
                View->SetNumberField(TEXT("gpu_drain_ms"), DrainMs);
                View->SetNumberField(TEXT("timed_wall_ms"), TimedWallMs);
            }
            View->SetArrayField(TEXT("engine_frame_samples_ms"), Samples);
            Results.Add(MakeShared<FJsonValueObject>(View));
            ++ViewIndex;
            if (ViewIndex == Views.Num())
                return Stop(SaveReport(), TEXT("Continuous MeshSuite run finished"));
            Submitted = 0;
            Completed = 0;
            TimedWallMs = 0.0;
            Samples.Reset();
            Last.Reset();
            return;
        }

        const FContinuousView View = Views[ViewIndex];
        const int32 CameraIndex = ViewIndex;
        const auto Frame = MakeShared<FContinuousFrame, ESPMode::ThreadSafe>();
        const bool bKeep = Submitted + 1 == Warmup + Iterations;
        Pending.Add(Frame);
        if (bKeep)
            Last = Frame;
        ++Submitted;
        ENQUEUE_RENDER_COMMAND(MeshContinuousFrame)([this, View, CameraIndex, Frame, bKeep](FRHICommandListImmediate& Commands)
        {
            if (SplatDraw)
            {
                TRefCountPtr<FRDGPooledBuffer> Scratch;
                Frame->bRendered = SplatDraw(Commands, CameraIndex, Extent, View.Camera, View.Transform, View.Projection,
                    View.Background, bKeep ? Frame->BufferImage : Scratch);
            }
            else
            {
                FRDGBuilder Graph(Commands);
                TRefCountPtr<IPooledRenderTarget> Scratch;
                auto& Target = bKeep ? Frame->Image : Scratch;
                const EPixelFormat Format = bOutputRGBA8 ? PF_R8G8B8A8 : PF_A32B32G32R32F;
                if (bStandard || UnityRaster)
                {
                    const FUnityRasterTargets Targets = RegisterOuterTargets(Graph, Format);
                    Frame->bRendered = Targets.Color != Targets.Resolve;
                    if (Frame->bRendered)
                    {
                        if (bStandard)
                            Frame->bRendered = StandardMesh.AddFrame(Commands, Graph, Targets, Count, View.Projection,
                                Weights, Frame->ActualSamples);
                        else
                            UnityRaster(Graph, Targets, View.Camera, View.Forward, View.Projection, Frame->ActualSamples);
                        // First register the producer passes. RDG validates that
                        // new textures have a producer at QueueTextureExtraction.
                        if (Frame->bRendered && !OuterColor)
                        {
                            Graph.QueueTextureExtraction(Targets.Color, &OuterColor, ERHIAccess::RTV);
                            Graph.QueueTextureExtraction(Targets.Resolve, &OuterResolve);
                            Graph.QueueTextureExtraction(Targets.Depth, &OuterDepth, ERHIAccess::DSVWrite);
                        }
                    }
                }
                else
                {
                    AddOpaqueRasterFrame(Graph, Extent, View.Background,
                        [&](FRDGBuilder& Builder, FRDGTextureRef Color, FRDGTextureRef Depth)
                        {
                            AddOpaqueSHDraw(Builder, Color, Depth, Count, Degree, Coefficients, View.Camera,
                                View.Projection, Weights, EOpaqueSHGeometry::Mesh,
                                [&](FRDGBuilder& B, FMeshTerminalSolidVS::FParameters& V)
                                {
                                    V.Indices = ResidentFloats(B, TEXT("MeshIndices"), Weights.Indices, Weights.GPUIndices);
                                }, true);
                        }, Target, ResolveMeshTerminal4x);
                }
                Graph.Execute();
                if (bKeep && (bStandard || UnityRaster))
                    Frame->Image = OuterResolve;
            }
            if (bKeep || UsesBoundedQueue())
            {
                Frame->Fence = RHICreateGPUFence(TEXT("MeshContinuousFrame"));
                if (Frame->Fence)
                    Commands.WriteGPUFence(Frame->Fence);
            }
            if (UsesBoundedQueue())
                Commands.ImmediateFlush(EImmediateFlushType::DispatchToRHIThread);
            Frame->bRecorded.Store(true);
        });
    }

private:
    bool UsesBoundedQueue() const
    {
        return !bUnityProtocol || (!bCaptureQuality && !bEngineManagedTiming);
    }

    FUnityRasterTargets RegisterOuterTargets(FRDGBuilder& Graph, EPixelFormat Format)
    {
        if (OuterColor)
        {
            const FUnityRasterTargets Targets{ Graph.RegisterExternalTexture(OuterColor),
                Graph.RegisterExternalTexture(OuterResolve), Graph.RegisterExternalTexture(OuterDepth) };
            Graph.SetTextureAccessFinal(Targets.Color, ERHIAccess::RTV);
            Graph.SetTextureAccessFinal(Targets.Depth, ERHIAccess::DSVWrite);
            return Targets;
        }

        constexpr uint8 SampleCount = 2;
        const auto Color = CreateTextureMSAA(Graph,
            FRDGTextureDesc::Create2D(Extent, Format, FClearValueBinding::Transparent,
                TexCreate_RenderTargetable, 1, SampleCount),
            TEXT("MeshSuiteOuterColorMSAA"), TEXT("MeshSuiteOuterResolve"));
        if (Color.Target == Color.Resolve)
            return { Color.Target, Color.Resolve, nullptr };
        const auto Depth = Graph.CreateTexture(FRDGTextureDesc::Create2D(Extent, PF_DepthStencil,
            FClearValueBinding::DepthFar, TexCreate_DepthStencilTargetable, 1, SampleCount),
            TEXT("MeshSuiteOuterDepthMSAA"));
        return { Color.Target, Color.Resolve, Depth };
    }

    bool LoadMeshGeometry(const FString& Asset, const TSharedPtr<FJsonObject>& Manifest, int32 Vertices)
    {
        const auto IndexInfo = Manifest->GetObjectField(TEXT("buffers"))->GetObjectField(TEXT("indices"));
        if (!ReadFloatBuffer(Asset, Manifest, TEXT("positions"), int64(Vertices)*3, Weights.Positions) ||
            IndexInfo->GetStringField(TEXT("dtype")) != TEXT("int32") ||
            !FFileHelper::LoadFileToArray(Weights.Indices, *FPaths::Combine(Asset, IndexInfo->GetStringField(TEXT("file")))) ||
            Weights.Indices.Num() != int64(Count)*12)
            return false;
        const auto* Indices = reinterpret_cast<const uint32*>(Weights.Indices.GetData());
        for (int32 I = 0; I < Count*3; ++I)
            if (Indices[I] >= uint32(Vertices))
                return false;
        return true;
    }

    bool LoadStandardJob(const FString& Path, int32 Vertices)
    {
        TSharedPtr<FJsonObject> Job;
        const TArray<TSharedPtr<FJsonValue>>* Rows = nullptr;
        const bool bBaked = Method == TEXT("diffsoup");
        if (!ReadJson(Path, Job) ||
            (!bBaked && (Job->GetStringField(TEXT("method")) != Method ||
                Job->GetStringField(TEXT("appearance")) != TEXT("sh_dc_vertex_color") ||
                Job->GetIntegerField(TEXT("vertex_count")) != Vertices)) ||
            Job->GetStringField(TEXT("checkpoint_sha256")) != Checkpoint ||
            Job->GetIntegerField(TEXT("width")) != Extent.X || Job->GetIntegerField(TEXT("height")) != Extent.Y ||
            Job->GetIntegerField(TEXT("triangle_count")) != Count ||
            !Job->TryGetArrayField(TEXT("views"), Rows))
            return false;
        if (!ApplyClipRows(*Rows, false))
            return false;
        if (!bBaked)
            return StandardMesh.LoadColors(FPaths::GetPath(Path), Vertices);

        const FString Asset = Job->GetStringField(TEXT("asset"));
        TSharedPtr<FJsonObject> Bake;
        return ReadJson(FPaths::Combine(Asset, TEXT("manifest.json")), Bake) &&
            Bake->GetStringField(TEXT("method")) == Method &&
            Bake->GetObjectField(TEXT("source"))->GetStringField(TEXT("checkpoint_sha256")) == Checkpoint &&
            LoadMeshGeometry(Asset, Bake, Vertices) && StandardMesh.LoadBake(Asset, Vertices);
    }

    bool ApplyClipRows(const TArray<TSharedPtr<FJsonValue>>& Cameras, bool bReadPosition, bool bReadForward = false)
    {
        for (auto& View : Views)
        {
            const auto* Row = Cameras.FindByPredicate([&](const auto& Value)
            {
                const auto Entry = Value->AsObject();
                return Entry && Entry->GetStringField(TEXT("name")) == View.Name;
            });
            const TArray<TSharedPtr<FJsonValue>>* Matrix = nullptr;
            if (!Row || !(*Row)->AsObject()->TryGetArrayField(TEXT("clip_rows"), Matrix) || Matrix->Num() != 16)
                return false;
            if (bReadPosition && !ReadVector((*Row)->AsObject(), TEXT("camera_position"), View.Camera))
                return false;
            if (bReadForward && (!ReadVector((*Row)->AsObject(), TEXT("camera_forward"), View.Forward) ||
                !FMath::IsNearlyEqual(View.Forward.SquaredLength(), 1.0f, 1e-5f)))
                return false;
            for (int32 I = 0; I < 16; ++I)
            {
                const double Value = (*Matrix)[I]->AsNumber();
                if (!FMath::IsFinite(Value))
                    return false;
                View.Projection[I / 4][I % 4] = static_cast<float>(Value);
            }
        }
        return true;
    }

    static bool WaitForFrame(const FFramePtr& Frame)
    {
        if (!Frame->bRecorded.Load() || !Frame->Fence ||
            Frame->Fence->NumPendingWriteCommands.GetValue() != 0 || !Frame->Fence->Poll())
        {
            ENQUEUE_RENDER_COMMAND(MeshContinuousBackpressure)([Frame](FRHICommandListImmediate& Commands)
            {
                if (Frame->Fence)
                {
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION == 4
                    SubmitMeshSuiteWorkAndWait(Commands);
#else
                    Frame->Fence->Wait(Commands, Commands.GetGPUMask());
#endif
                }
            });
            FlushRenderingCommands();
            if (!Frame->Fence || !Frame->Fence->Poll())
                return false;
        }
        return true;
    }

    bool IsRendered(const FFramePtr& Frame) const
    {
        return Frame->bRecorded.Load() && Frame->bRendered &&
            (!(bStandard || UnityRaster) || Frame->ActualSamples == FIntPoint(2, 2));
    }

    bool FinishOldest()
    {
        const FFramePtr& Frame = Pending[0];
        if (!WaitForFrame(Frame) || !IsRendered(Frame))
            return false;
        Pending.RemoveAt(0);
        ++Completed;
        return true;
    }

    bool SaveValidationImage()
    {
        if (!Last || (SplatDraw ? !Last->BufferImage.IsValid() : !Last->Image.IsValid()))
            return false;
        TArray<uint8> Pixels;
        ENQUEUE_RENDER_COMMAND(MeshContinuousValidation)([&](FRHICommandListImmediate& Commands)
        {
            FRDGBuilder Graph(Commands);
            if (SplatDraw)
            {
                ReadbackBuffer(Commands, Graph, Graph.RegisterExternalBuffer(Last->BufferImage),
                    Extent.X * Extent.Y * 16, Pixels);
                return;
            }
            FRHIGPUTextureReadback Copy(TEXT("MeshContinuousValidation"));
            AddEnqueueCopyPass(Graph, &Copy, Graph.RegisterExternalTexture(Last->Image));
            Graph.Execute();
            SubmitMeshSuiteWorkAndWait(Commands);
            if (!Copy.IsReady())
                return;
            int32 Pitch = 0, Height = 0;
            const auto* Data = static_cast<const uint8*>(Copy.Lock(Pitch, &Height));
            if (!Data)
                return;
            ON_SCOPE_EXIT { Copy.Unlock(); };
            if (Pitch < Extent.X || Height < Extent.Y)
                return;
            Pixels.SetNumUninitialized(Extent.X * Extent.Y * 16);
            for (int32 Y = 0; Y < Extent.Y; ++Y)
            {
                uint8* Row = Pixels.GetData() + int64(Y)*Extent.X*16;
                if (bOutputRGBA8)
                {
                    const uint8* Source = Data + int64(Y)*Pitch*4;
                    auto* Channels = reinterpret_cast<float*>(Row);
                    for (int32 I = 0; I < Extent.X * 4; ++I)
                        Channels[I] = Source[I] / 255.0f;
                }
                else
                    FMemory::Memcpy(Row, Data + int64(Y)*Pitch*16, Extent.X*16);
            }
        });
        FlushRenderingCommands();
        const FString Folder = FPaths::Combine(Output, Views[ViewIndex].Name);
        return !Pixels.IsEmpty() && IFileManager::Get().MakeDirectory(*Folder, true) &&
            FFileHelper::SaveArrayToFile(Pixels, *FPaths::Combine(Folder, TEXT("ue_rgba.f32")));
    }

    bool SaveReport() const
    {
        auto Report = MakeShared<FJsonObject>();
        Report->SetStringField(TEXT("checkpoint_sha256"), Checkpoint);
        Report->SetStringField(TEXT("gpu_adapter"), GRHIAdapterName);
        Report->SetStringField(TEXT("rhi"), GDynamicRHI->GetName());
        Report->SetNumberField(TEXT("width"), Extent.X);
        Report->SetNumberField(TEXT("height"), Extent.Y);
        Report->SetStringField(TEXT("method"), Method);
        const TCHAR* CustomMode = TEXT("centroid_4x");
        if (Method == TEXT("mesh-splatting") && UnityRaster)
            CustomMode = TEXT("mesh_unity_centroid_4x");
        else if (Method == TEXT("diffsoup"))
            CustomMode = UnityRaster ? TEXT("diffsoup_unity_raster") : TEXT("diffsoup_gpu_sort");
        else if (Method == TEXT("2dts"))
            CustomMode = UnityRaster ? TEXT("d2ts_unity_raster") : TEXT("d2ts_gpu_sort");
        else if (Method == TEXT("triangle-splatting"))
            CustomMode = UnityRaster ? TEXT("triangle_unity_raster") : TEXT("triangle_gpu_sort");
        Report->SetStringField(TEXT("render_mode"), bStandard ? TEXT("standard") : CustomMode);
        Report->SetNumberField(TEXT("render_scaling"), !bStandard && Method == TEXT("mesh-splatting") ? 4 : 1);
        if (bStandard || UnityRaster)
        {
            Report->SetStringField(TEXT("render_target"), bOutputRGBA8 ? TEXT("rgba8_unorm") : TEXT("rgba32f"));
            Report->SetNumberField(TEXT("color_msaa_samples"), 2);
            Report->SetNumberField(TEXT("depth_msaa_samples"), 2);
        }
        if (bStandard)
        {
            Report->SetStringField(TEXT("geometry_submission"), TEXT("indexed"));
            Report->SetStringField(TEXT("vertex_input"), TEXT("hardware_streams"));
        }
        Report->SetNumberField(TEXT("warmup_per_view"), Warmup);
        Report->SetNumberField(TEXT("iterations_per_view"), Iterations);
        if (bUnityProtocol)
        {
            Report->SetStringField(TEXT("depth_target"), TEXT("d24_unorm_s8"));
            Report->SetStringField(TEXT("outer_targets"), TEXT("persistent_per_player"));
            Report->SetStringField(TEXT("frame_pacing"), UsesBoundedQueue() ?
                TEXT("bounded_gpu_completion") : TEXT("engine_managed"));
            Report->SetStringField(TEXT("launch_surface"), FParse::Param(FCommandLine::Get(), TEXT("RenderOffscreen")) ?
                TEXT("offscreen") : TEXT("windowed"));
            Report->SetStringField(TEXT("frame_time_source"), UsesViewportFrameClock() ?
                TEXT("ue_frame_clock_at_viewport_tick") : TEXT("on_begin_frame_wall_clock"));
            Report->SetBoolField(TEXT("image_readback"), bCaptureQuality);
        }
        if (UsesBoundedQueue())
            Report->SetNumberField(TEXT("max_frames_in_flight"), ContinuousQueueLimit);
        Report->SetArrayField(TEXT("views"), Results);
        FString Text;
        return FJsonSerializer::Serialize(Report, TJsonWriterFactory<>::Create(&Text)) &&
            FFileHelper::SaveStringToFile(Text, *FPaths::Combine(Output, TEXT("continuous_result.json")),
                FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
    }

    void Stop(bool bSuccess, const TCHAR* Message)
    {
        bDone = true;
        if (bSuccess)
        {
            UE_LOG(LogMeshSuiteNative, Display, TEXT("%s"), Message);
        }
        else
        {
            UE_LOG(LogMeshSuiteNative, Error, TEXT("%s"), Message);
        }
        FPlatformMisc::RequestExitWithStatus(false, bSuccess ? 0 : 1, TEXT("MeshSuiteContinuous"));
    }

    FMeshWeights Weights;
    FStandardContinuousMesh StandardMesh;
    FContinuousSplatDraw SplatDraw;
    FUnityRasterDraw UnityRaster;
    TRefCountPtr<IPooledRenderTarget> OuterColor, OuterResolve, OuterDepth;
    TArray<FContinuousView> Views;
    TArray<FFramePtr> Pending;
    TArray<TSharedPtr<FJsonValue>> Samples, Results;
    FFramePtr Last;
    FString Output, Checkpoint, Method;
    FIntPoint Extent;
    int32 Count = 0, Degree = 0, Coefficients = 0, Warmup = 0, Iterations = 0;
    int32 ViewIndex = 0, Submitted = 0, Completed = 0;
    double Previous = 0.0;
    double PreviousFrameStart = 0.0;
    double TimedWallMs = 0.0;
    bool bDone = false;
    bool bStandard = false;
    bool bCaptureQuality = false;
    bool bUnityProtocol = false;
    bool bEngineManagedTiming = false;
    bool bViewportFrameClock = false;
    bool bOutputRGBA8 = false;
};
}

void StartMeshSuiteContinuous()
{
    FString JobPath;
    const auto Run = MakeShared<FContinuousRenderRun>();
    if (!GEngine || !GDynamicRHI || !FParse::Value(FCommandLine::Get(), TEXT("MeshSuiteContinuousJob="), JobPath) ||
        !Run->Initialize(JobPath))
    {
        UE_LOG(LogMeshSuiteNative, Error, TEXT("Invalid MeshSuite continuous benchmark job: %s"), *JobPath);
        FPlatformMisc::RequestExitWithStatus(false, 1, TEXT("MeshSuiteContinuousSetup"));
        return;
    }
    if (Run->UsesViewportFrameClock())
    {
        UGameViewportClient* Client = GEngine->GameViewport;
        if (!Client || !Client->Viewport)
        {
            UE_LOG(LogMeshSuiteNative, Error, TEXT("Windowed FPS requires a game viewport"));
            FPlatformMisc::RequestExitWithStatus(false, 1, TEXT("MeshSuiteContinuousSetup"));
            return;
        }
        // The viewport ticks after the engine has updated the current frame time.
        Client->OnTick().AddLambda([Run, Client](float) { Run->Tick(Client->Viewport); });
    }
    else
    {
        FCoreDelegates::OnBeginFrame.AddLambda([Run]() { Run->Tick(); });
    }
}
