using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

// Owns GPU DSP and its asynchronous PCM readback. Scene/timeline contracts are
// shared with the CPU reference, but no path or intermediate spectrum is read back.
internal sealed partial class GpuAudio : IDisposable
{
    struct ClipInfo { public int first,length,row,enabled; }
    readonly ComputeShader shader;
    readonly CommandBuffer commands;
    readonly TakeRender.Settings settings;
    readonly TakeRender.Signal[] signals;
    readonly int pairs,listeners,channels,capacity,fft,bins,history,maximumBlock,slots,hopSlots;
    readonly RayTransport.Layout layout;
    readonly int reset,compare,commit,groups,match,filter,input,sum,inverse,write,materialGlobal,padGlobal,filterGlobal,inputGlobal,sumGlobal,saveGlobal,reverse,butterfly;
    readonly int[] kernels,transformKernels;
    readonly List<ComputeBuffer> owned=new List<ComputeBuffer>();
    readonly ComputeBuffer args,hopArgs,headsPose,source,work,transform,output,sourceClocks;
    readonly int[] planeRows;
    readonly int[] filterOffsets;
    readonly float[] download;
    readonly Vector4[] poses;
    readonly bool[] audibleSources;
    readonly Action<AsyncGPUReadbackRequest> completion;
    AsyncGPUReadbackRequest request;
    bool initialized,pending,completed,failed,disposed;
    long cursor,uploaded,responseSample,readbackStarted,readbackCompleted;
    int requested,queued,poseCursor;
    uint previousResponses,previousReused,previousFilters,previousInputFfts;
    const int Header=8,SumTiles=16,HopSlots=4;
    // The spectral hops rendered per batch (README part 58), at most the per-hop buffers' slots (4 below transforms of
    // 2,048, else 1); 1 renders hop by hop, the same samples bit for bit (checks and measurements).
    internal int HopBatch {get=>hopBatch;set=>hopBatch=Math.Clamp(value,1,hopSlots);}
    int hopBatch;
    public TakeRender.AudioDiagnostics Diagnostics {get;}=new TakeRender.AudioDiagnostics();
    public long NumericBytes {get;private set;}
    // Profiling only (MeasurePathLiveBudget): the path kernels built once and then left (a bound on their cost).
    internal bool SkipPathKernels,SkipLateConvolution;   // (the late convolution left out: a bound on its cost)
    public int ResponseSupportSamples {get;private set;}
    public bool IsPending=>pending;
    public long UploadedBytes {get;private set;}
    public long ReadbackBytes {get;private set;}
    public static bool Selected(TakeRender.Settings settings,ComputeShader transport) =>
        transport!=null && settings.transport==TakeRender.Transport.Raytraced && settings.audioBackend==TakeRender.AudioBackend.Gpu &&
        // the offline histogram export and import are CPU features of PathReverb
        string.IsNullOrEmpty(settings.pathHistogramExport) && string.IsNullOrEmpty(settings.pathHistogramImport);
    public GpuAudio(AcousticTake.Scene scene,int rate,TakeRender.Settings settings,TakeRender.Signal[] signals,int maximumResponses=1,bool transported=false)
    {
        Emission.Configure(scene,signals);AudioSourcePlane.ValidateRender(scene,settings);layout=new RayTransport.Layout(scene,settings);slots=layout.MaximumSlots;
        audibleSources=new bool[signals.Length];
        for(int s=0;s<signals.Length;s++)audibleSources[s]=scene.listeners.Length>1 || scene.sources[s].mutedListenerPlusOne!=1;
        this.settings=settings;this.signals=signals;listeners=scene.listeners.Length;channels=settings.ChannelsPerListener;pairs=signals.Length*listeners;
        capacity=layout.Capacity;maximumBlock=checked(settings.responseStepSamples*maximumResponses+settings.LatePartition); // the path reverb's input lookahead (InputEnd)
        var hrtf=channels==2?Hrtf.Load(rate):null;int taps=hrtf?.Taps??1;
        fft=1;while(fft<settings.fftSize+taps+settings.spectralHop-2)fft=checked(fft*2);bins=fft/2+1;
        hopSlots=fft<=2048?HopSlots:1;hopBatch=hopSlots;
        history=checked((int)settings.HistorySamples(rate)+fft+maximumBlock);
        download=new float[checked(maximumBlock*listeners*channels+Header)];
        poses=new Vector4[listeners*2];completion=Complete;
        var asset=Resources.Load<ComputeShader>("Acoustics/GpuAudio");
        if(asset==null)throw new InvalidOperationException("Missing GPU audio compute shader.");
        try
        {
            commands=new CommandBuffer {name="Acoustics GPU audio"};
            shader=UnityEngine.Object.Instantiate(asset);
            reset=Kernel("AudioReset");compare=Kernel("AudioCompare");commit=Kernel("AudioCommit");groups=Kernel("AudioGroups");match=Kernel("AudioMatch");filter=Kernel("AudioFilter");input=Kernel("AudioInput");sum=Kernel("AudioSumTiles");inverse=Kernel("AudioInverse");write=Kernel("AudioWrite");
            materialGlobal=Kernel("AudioMaterialGlobal");padGlobal=Kernel("AudioPadGlobal");filterGlobal=Kernel("AudioFilterGlobal");inputGlobal=Kernel("AudioInputGlobal");sumGlobal=Kernel("AudioSumGlobal");saveGlobal=Kernel("AudioSaveGlobal");reverse=Kernel("AudioBitReverse");butterfly=Kernel("AudioButterfly");
            lateInput=Kernel("LateInput");lateSum=Kernel("LateSum");lateInverse=Kernel("LateInverse");lateWrite=Kernel("LateWrite");
            pathGroups=Kernel("PathGroups");pathFilter=Kernel("PathFilter");pathPieces=Kernel("PathPieces");pathPowers=Kernel("PathPowers");
            pathSlideSelect=Kernel("PathSlideSelect");pathBandInput=Kernel("PathBandInput");pathSlide=Kernel("PathSlide");
            modeSynthesis=Kernel("RoomModeSynthesis");modeFft=Kernel("RoomModeFft");modeCross=Kernel("RoomModeCross");modeAdd=Kernel("RoomModeAdd");
            kernels=new[]{reset,compare,commit,groups,match,filter,input,sum,inverse,write,materialGlobal,padGlobal,filterGlobal,inputGlobal,sumGlobal,saveGlobal,reverse,butterfly,lateInput,lateSum,lateInverse,lateWrite,
                pathGroups,pathFilter,pathPieces,pathPowers,pathSlideSelect,pathBandInput,pathSlide,modeSynthesis,modeFft,modeCross,modeAdd};
            transformKernels=new[]{materialGlobal,padGlobal,sumGlobal,saveGlobal,reverse,butterfly};
            int hash=checked(slots*2+1);
            Buffer("AudioRanges",pairs,8).SetData(layout.Ranges);Buffer("AudioOwners",capacity,4).SetData(layout.Owners);
            Buffer("AudioMeta",23,4).SetData(new uint[23]);
            Buffer("AudioPairState",pairs,16).SetData(new uint[pairs*4]);
            Buffer("AudioLast",capacity,RayTransport.PathStride).SetData(new RayTransport.Path[capacity]);
            Buffer("AudioMatches",checked(capacity*2),4);Buffer("AudioPaths",checked(capacity*2),RayTransport.PathStride);Buffer("AudioCounts",pairs*2,4).SetData(new uint[pairs*2]);
            args=Buffer("AudioArgs",pairs*6,4,ComputeBufferType.IndirectArguments|ComputeBufferType.Structured);args.SetData(new uint[pairs*6]);
            hopArgs=Buffer("AudioHopArgs",6,4,ComputeBufferType.IndirectArguments|ComputeBufferType.Structured);hopArgs.SetData(new uint[6]);
            Buffer("AudioTable",checked(pairs*hash),8);Buffer("AudioHeads",capacity,4);Buffer("AudioNext",capacity,4);Buffer("AudioBlends",checked(hopSlots*2*capacity),32);
            headsPose=Buffer("AudioHeadsPose",checked(poses.Length*maximumResponses),16);
            Buffer("AudioHeadHistory",poses.Length*2,16);
            source=Buffer("AudioSource",checked(signals.Length*history),4,mode:ComputeBufferMode.SubUpdates);
            // One immutable PCM upload per plane clip; only event clocks/gain stream per source.
            planeRows=new int[signals.Length];Array.Fill(planeRows,-1);
            var clipInfo=new ClipInfo[signals.Length];var clipData=new List<float>();
            var clipOffsets=new Dictionary<float[],int>();int planeCount=0;
            if(scene.planes!=null)foreach(var plane in scene.planes)
            {
                var pcm=signals[plane.source].Clip;
                if(pcm==null || pcm.Length==0)throw new InvalidOperationException("Rain plane requires decoded clip PCM.");
                if(!clipOffsets.TryGetValue(pcm,out int first)){first=clipData.Count;clipOffsets.Add(pcm,first);clipData.AddRange(pcm);}
                planeRows[plane.source]=planeCount;
                clipInfo[plane.source]=new ClipInfo{first=first,length=pcm.Length,row=planeCount++,enabled=checked(1+plane.burstDurationSamples)|(plane.generatorVersion>=2?int.MinValue:0)};
            }
            Buffer("AudioClipInfo",clipInfo.Length,16).SetData(clipInfo);
            var clips=Buffer("AudioClips",Math.Max(1,clipData.Count),4);if(clipData.Count>0)clips.SetData(clipData);
            sourceClocks=Buffer("AudioSourceClocks",Math.Max(1,checked(planeCount*history)),16,mode:ComputeBufferMode.SubUpdates);

            // Material spectra are shared by both ears. Head endpoints reuse scratch per bank's hop.
            // The immutable self-monitor mask changes storage, never source/listener IDs.
            filterOffsets=new int[pairs];var groupLimits=new int[pairs];int filterCapacity=0,maximumGroups=0;
            for(int p=0;p<pairs;p++)
            {
                bool audible=scene.sources[p/listeners].mutedListenerPlusOne!=p%listeners+1;
                groupLimits[p]=transported?layout.GroupLimits[p]:layout.Ranges[p].y;
                filterOffsets[p]=audible?filterCapacity:-1;
                if(audible){filterCapacity=checked(filterCapacity+groupLimits[p]);maximumGroups=Math.Max(maximumGroups,groupLimits[p]);}
            }
            Buffer("AudioFilterPairs",pairs,4).SetData(filterOffsets);Set("AudioFilterCapacity",filterCapacity);
            Buffer("AudioGroupLimits",pairs,4).SetData(groupLimits);
            int filterElements=Math.Max(1,checked(2*filterCapacity*bins));
            Buffer("AudioFilters",filterElements,8);
            Diagnostics.pathCapacity=capacity;Diagnostics.filterBytes=filterElements*8L;
            Buffer("AudioSums",checked(hopSlots*listeners*channels*SumTiles*bins),16);Set("AudioTiles",SumTiles);Set("AudioHopSlots",hopSlots);
            // Shared FFTs only write their nonredundant bins. Global filter preparation
            // runs pair by pair, so its separate transform scratch can reuse the same rows.
            int workStride=fft<=2048?bins:fft;
            work=Buffer("AudioWork",Math.Max(1,checked(hopSlots*filterCapacity*workStride)),8);
            transform=fft>2048?Buffer("AudioTransform",checked(Math.Max(maximumGroups,listeners*channels)*fft),8):work;
            Buffer("AudioBlocks",checked(hopSlots*2*listeners*channels*settings.spectralHop),4).SetData(new float[hopSlots*2*listeners*channels*settings.spectralHop]);
            output=Buffer("AudioOutput",download.Length,4);
            var twiddles=new Vector2[1024];for(int j=0;j<twiddles.Length;j++)twiddles[j]=new Vector2((float)Math.Cos(-2*Math.PI*j/2048),(float)Math.Sin(-2*Math.PI*j/2048));
            Buffer("AudioTwiddles",twiddles.Length,8).SetData(twiddles);
            PrepareEars(hrtf);
            PrepareLate(rate);PreparePath(settings,rate);PrepareModes(scene,rate);
            if(settings.pathDenoise)
            {
                var (weights,header)=PathDenoiser.LoadBundled();var denoise=Resources.Load<ComputeShader>(PathDenoiser.ShaderResource);
                if(weights==null || denoise==null)throw new InvalidOperationException("pathDenoise needs Resources/Acoustics/PathDenoise and "+PathDenoiser.ShaderResource+".");
                EnablePathDenoiser(denoise,weights,header);
            }
            Set("AudioPairs",pairs);Set("AudioListeners",listeners);Set("AudioChannels",channels);Set("AudioCapacity",capacity);Set("AudioHashSize",hash);
            Set("AudioSize",settings.fftSize);Set("AudioFft",fft);Set("AudioBins",bins);Set("AudioHop",settings.spectralHop);Set("AudioRate",rate);Set("AudioHrir",taps);Set("AudioHistory",history);
            Set("AudioWorkStride",workStride);
            Set("AudioRadius",settings.sincRadius);Set("AudioSinc",settings.delayFilter==TakeRender.DelayFilter.WindowedSinc?1:0);
            Set("AudioLatency",settings.fftSize/2+(settings.delayFilter==TakeRender.DelayFilter.WindowedSinc?settings.sincRadius:0));shader.SetFloat("AudioMaximumDelay",settings.maximumDelaySeconds);
            NumericBytes+=(long)download.Length*4+poses.Length*16L+audibleSources.Length+filterOffsets.Length*4L+
                (layout.Owners.Length+layout.RayCounts.Length+layout.GroupLimits.Length)*4L+(layout.Ranges.Length+layout.DirectSites.Length)*8L;
            Submit();
        }
        catch {Dispose();throw;}
    }
    int Kernel(string name) {int k=shader.FindKernel(name);if(!shader.IsSupported(k))throw new NotSupportedException("GPU audio kernel unavailable: "+name);return k;}
    ComputeBuffer Buffer(string name,int count,int stride,ComputeBufferType type=ComputeBufferType.Default,ComputeBufferMode mode=ComputeBufferMode.Immutable)
    {
        var buffer=new ComputeBuffer(count,stride,type,mode);owned.Add(buffer);NumericBytes+=(long)count*stride;
        foreach(int k in kernels)shader.SetBuffer(k,name,buffer);return buffer;
    }
    void Set(string name,int value)=>commands.SetComputeIntParam(shader,name,value);
    void Clock(string name,long sample)=>commands.SetComputeIntParams(shader,name,unchecked((int)sample),unchecked((int)(sample>>32)));
    // Measurement (MeasurePathLiveBudget async=1): the synthesis on the background compute queue. It waits for the graphics queue's
    // work so far (the tracer), and the readback waits for it.
    internal bool AsyncCompute{get=>asyncCompute;set{asyncCompute=value;Reset(commands);}}bool asyncCompute;
    CommandBuffer gateCommands,doneCommands;GraphicsFence synthesisDone;bool synthesisDoneValid;
    // Clear resets a buffer's execution flags, so every refill starts by setting them again.
    void Reset(CommandBuffer c){c.Clear();if(asyncCompute)c.SetExecutionFlags(CommandBufferExecutionFlags.AsyncCompute);}
    void Submit()
    {
        if(AsyncCompute)
        {
            gateCommands??=new CommandBuffer{name="Acoustics GPU audio gate"};doneCommands??=new CommandBuffer{name="Acoustics GPU audio done"};
            var gate=Graphics.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation,SynchronisationStageFlags.ComputeProcessing);
            Reset(gateCommands);gateCommands.WaitOnAsyncGraphicsFence(gate,SynchronisationStageFlags.ComputeProcessing);
            Graphics.ExecuteCommandBufferAsync(gateCommands,ComputeQueueType.Background);
            Graphics.ExecuteCommandBufferAsync(commands,ComputeQueueType.Background);
            Reset(doneCommands);synthesisDone=doneCommands.CreateAsyncGraphicsFence();
            Graphics.ExecuteCommandBufferAsync(doneCommands,ComputeQueueType.Background);synthesisDoneValid=true;
        }
        else Graphics.ExecuteCommandBuffer(commands);
        Reset(commands);
    }
    void PrepareEars(Hrtf hrtf)
    {
        int directions=hrtf?.DirectionCount??1;var spectra=Hrtf.Spectra(hrtf,fft);
        Buffer("AudioEars",spectra.Length,8).SetData(spectra);
        var rings=new SortedDictionary<float,List<Vector2>>();
        for(int i=0;i<directions;i++)
        {
            Vector3 d=hrtf==null?Vector3.forward:hrtf.Direction(i);float elevation=Mathf.Asin(Mathf.Clamp(d.y,-1,1));
            if(!rings.TryGetValue(elevation,out var ring)){ring=new List<Vector2>();rings.Add(elevation,ring);}ring.Add(new Vector2(Mathf.Atan2(d.x,d.z),i));
        }
        var rows=new Vector4[rings.Count];var angles=new Vector2[directions];int row=0,offset=0;
        foreach(var item in rings){item.Value.Sort((a,b)=>a.x.CompareTo(b.x));rows[row++]=new Vector4(item.Key,offset,item.Value.Count,0);foreach(var angle in item.Value)angles[offset++]=angle;}
        Buffer("AudioRings",rows.Length,16).SetData(rows);Buffer("AudioAngles",angles.Length,8).SetData(angles);Set("AudioRingCount",rows.Length);
    }
    // late: the solved frame's late energy; default renders no late field.
    public void SetResponse(long sample,bool cut,ComputeBuffer arrivals,int offset,AcousticTake.Scene scene,AcousticTake.State[] states,long? anchor=null,AcousticTake.State[] headStates=null,RayTransport.LateFrame late=default)
    {
        if(disposed || pending || sample!=cursor)throw new InvalidOperationException("GPU response must match the owned audio cursor.");
        int changed=0;headStates??=states;
        foreach(var state in states)cut|=(state.flags&AcousticTake.StateFlags.Cut)!=0;
        for(int l=0;l<listeners;l++)
        {
            var state=headStates[scene.listeners[l]];bool enabled=TakeRender.Enabled(states[scene.listeners[l]],AcousticTake.StateFlags.Listener);
            var velocity=channels==2?Hrtf.HeadVelocity(state):Vector3.zero;
            var rotation=channels==2?new Vector4(state.rotation.x,state.rotation.y,state.rotation.z,state.rotation.w):new Vector4(0,0,0,1);
            var motion=new Vector4(enabled?1:0,velocity.x,velocity.y,velocity.z);
            changed|=!poses[l].Equals(rotation) || !poses[listeners+l].Equals(motion) || velocity.sqrMagnitude>0?1:0;
            if(poses[listeners+l].x!=motion.x)changed|=2; // Activity changes group membership; head motion does not.
            poses[l]=rotation;poses[listeners+l]=motion;
        }
        headsPose.SetData(poses,0,poseCursor*poses.Length,poses.Length);UploadedBytes+=poses.Length*16;
        Set("AudioPoseOffset",poseCursor*poses.Length);poseCursor++;
        foreach(int k in kernels)commands.SetComputeBufferParam(shader,k,"AudioArrivals",arrivals);
        Set("AudioOffset",offset);Set("AudioChanged",changed);Set("AudioInitialized",initialized?1:0);Set("AudioCut",cut?1:0);Clock("AudioResponseSample",sample);Clock("AudioSolveSample",anchor??sample);
        commands.BeginSample("Acoustics.GPU.Compare");
        commands.DispatchCompute(shader,reset,(pairs+63)/64,1,1);commands.DispatchCompute(shader,compare,(capacity+63)/64,1,1);commands.DispatchCompute(shader,commit,1,1,1);
        commands.EndSample("Acoustics.GPU.Compare");
        commands.BeginSample("Acoustics.GPU.Group");commands.DispatchCompute(shader,groups,pairs,1,1);commands.DispatchCompute(shader,match,pairs,1,1);commands.EndSample("Acoustics.GPU.Group");
        commands.BeginSample("Acoustics.GPU.Filters");
        Set("AudioWhich",0);Set("AudioBuildingFilter",1);
        for(int pair=0;pair<pairs;pair++)
        {
            Set("AudioPair",pair);
            if(fft<=2048)Dispatch(filter,pair,0);
            else
            {
                BindTransform(transform);Set("AudioTransformSize",settings.fftSize);Dispatch(materialGlobal,pair,0);
                FftGlobal(transform,settings.fftSize,true,pair,0);BindTransform(transform);Dispatch(padGlobal,pair,0);
                FftGlobal(work,fft,false,pair,0);Dispatch(filterGlobal,pair,0);
            }
        }
        commands.EndSample("Acoustics.GPU.Filters");
        SetPathResponse(sample,cut,late,scene,states);
        Submit();initialized=true;responseSample=sample;
    }
    void Dispatch(int kernel,int pair,int which)=>commands.DispatchCompute(shader,kernel,args,(uint)((which*pairs+pair)*3*4));
    void BindTransform(ComputeBuffer buffer)
    {
        foreach(int k in transformKernels)commands.SetComputeBufferParam(shader,k,"AudioTransform",buffer);
    }
    void FftGlobal(ComputeBuffer buffer,int size,bool inverse,int pair,int which,int count=0)
    {
        BindTransform(buffer);Set("AudioTransformSize",size);Set("AudioTransformInverse",inverse?1:0);Set("AudioTransformInput",count==0 && !inverse?1:0);
        Set("AudioTransformBase",buffer==work && count==0?Math.Max(0,filterOffsets[pair]):0);
        Set("AudioTransformPathBase",count==0?layout.Ranges[pair].x:0);
        if(count==0)Dispatch(reverse,pair,which);else commands.DispatchCompute(shader,reverse,count,1,1);
        for(int stage=2;;stage=checked(stage*2))
        {Set("AudioStage",stage);if(count==0)Dispatch(butterfly,pair,which);else commands.DispatchCompute(shader,butterfly,count,1,1);if(stage==size)break;}
    }
    // The source samples a render to `end` reads. The path reverb reads its input half a partition ahead (its band
    // filters' delay, inside the DSP latency): the input transform at partition boundary b, which serves the whole
    // block, needs samples to b + 3P/2 - latency; a render that ends inside that block needs them already.
    public long InputEnd(long end)
    {
        if(end<=0)return end;
        long last=(end-1)/latePartition*latePartition;
        return Math.Max(end,last+latePartition+latePartition/2-settings.DspLatencySamples);
    }
    public void PrepareInput(long end)
    {
        if(disposed || pending || queued!=0 || end<cursor || end-cursor>maximumBlock)throw new InvalidOperationException("Source uploads require a completed previous batch and a bounded input range.");
        for(int s=0;s<signals.Length;s++)if(audibleSources[s] && signals[s].ReadyEnd<end)throw new InvalidOperationException("GPU source input is not finalized.");
        while(uploaded<end)
        {
            int ring=(int)(uploaded%history),count=(int)Math.Min(Math.Min(end-uploaded,history-ring),maximumBlock);
            for(int s=0;s<signals.Length;s++)
            {
                // The previous PCM readback fences all source readers. Write this batch
                // before dispatch, retaining history + the entire pending batch in the ring.
                if(planeRows[s]>=0)
                {
                    var clock=sourceClocks.BeginWrite<TakeRender.Signal.ClipClock>(planeRows[s]*history+ring,count);
                    try {for(int n=0;n<count;n++)clock[n]=audibleSources[s]?signals[s].ReadClipClock(uploaded+n):default;}
                    finally {sourceClocks.EndWrite<TakeRender.Signal.ClipClock>(count);}
                    UploadedBytes+=count*16L;continue;
                }
                var mapped=source.BeginWrite<float>(s*history+ring,count);
                try {for(int n=0;n<count;n++)mapped[n]=audibleSources[s]?signals[s].Read(uploaded+n):0;}
                finally {source.EndWrite<float>(count);}
                UploadedBytes+=count*4L;
            }
            uploaded+=count;
        }
    }
    public void QueueRender(long sample,int count)
    {
        if(disposed || pending || sample!=cursor || count<1 || count>maximumBlock-queued)throw new InvalidOperationException("Invalid GPU audio submission.");
        if(!initialized)throw new InvalidOperationException("GPU audio needs a response before rendering.");
        // Uploaded samples were finalized by PrepareInput and remain owned for this batch.
        long need=InputEnd(checked(sample+count));
        if(uploaded<need)
        {
            if(queued!=0)throw new InvalidOperationException("Path audio needs its input half a partition ahead; submit whole partitions.");
            PrepareInput(need);
        }
        Set("AudioBuildingFilter",0);
        int hop=settings.spectralHop;
        for(int at=0;at<count;)
        {
            // A batch of hops: their spectra in one pass, then each hop's late block and PCM in order. A render that
            // starts inside a hop finishes it from the block its batch left in the hop's slot.
            long now=sample+at;int hops=1;
            if(now%hop==0){hops=Math.Min(hopBatch,(count-at+hop-1)/hop);SetHop(now,sample+count);QueueSpectra(hops);}
            for(int j=0;j<hops;j++)
            {
                now=sample+at;long block=now-now%hop;SetHop(block,sample+count);
                if(now%hop==0)QueueLateBlock(now);
                int first=(int)(now%hop),length=Math.Min(count-at,hop-first);
                Set("AudioWriteOffset",queued+at);Set("AudioWriteAt",first);Set("AudioWriteCount",length);
                commands.BeginSample("Acoustics.GPU.PCM");commands.DispatchCompute(shader,write,(length*listeners*channels+63)/64,1,1);
                if(lateReady)commands.DispatchCompute(shader,lateWrite,(length*listeners*channels+63)/64,1,1);
                commands.EndSample("Acoustics.GPU.PCM");at+=length;
            }
        }
        Submit();cursor+=count;queued+=count;
    }
    // The hop whose block starts at `block`: its clock, its source ring position and readable range, and its slot.
    void SetHop(long block,long end)
    {
        Clock("AudioBlockSample",block);Set("AudioRingAt",(int)(block%history));Set("AudioBlockNegative",block<=int.MaxValue?1:0);
        Set("AudioAvailableStart",checked((int)(Math.Max(0,uploaded-history)-block)));Set("AudioAvailableEnd",checked((int)(Math.Max(uploaded,end)-block)));
        Set("AudioHopSlot",(int)(block/settings.spectralHop%hopSlots));
    }
    // The spectra of `hops` hops from the current one, for the current filter and for the old one it crossfades from:
    // every pair's input transforms, the sums and the inverse transforms, one dispatch each over all the hops.
    void QueueSpectra(int hops)
    {
        int lanes=listeners*channels;Set("AudioHopCount",hops);
        for(int which=0;which<2;which++)
        {
            Set("AudioWhich",which);
            commands.BeginSample("Acoustics.GPU.InputFFT");
            if(fft<=2048)commands.DispatchCompute(shader,input,hopArgs,(uint)(which*3*4));
            else for(int pair=0;pair<pairs;pair++){Set("AudioPair",pair);Dispatch(inputGlobal,pair,which);FftGlobal(work,fft,false,pair,which);}
            commands.EndSample("Acoustics.GPU.InputFFT");commands.BeginSample("Acoustics.GPU.Mix");
            commands.DispatchCompute(shader,sum,(bins+63)/64,SumTiles,lanes*hops);
            if(fft<=2048)commands.DispatchCompute(shader,inverse,lanes*hops,1,1);
            else {BindTransform(transform);commands.DispatchCompute(shader,sumGlobal,lanes,1,1);FftGlobal(transform,fft,true,0,which,lanes);commands.DispatchCompute(shader,saveGlobal,lanes,1,1);}
            commands.EndSample("Acoustics.GPU.Mix");
        }
    }
    public void BeginReadback()
    {
        if(disposed || pending || queued==0)throw new InvalidOperationException("No queued GPU audio to read back.");
        requested=queued;queued=0;poseCursor=0;
        if(synthesisDoneValid){Graphics.WaitOnAsyncGraphicsFence(synthesisDone,SynchronisationStage.VertexProcessing);synthesisDoneValid=false;}
        completed=false;failed=false;int bytes=checked((requested*listeners*channels+Header)*4);ReadbackBytes+=bytes;
        readbackStarted=System.Diagnostics.Stopwatch.GetTimestamp();
        if(SystemInfo.supportsAsyncGPUReadback)request=AsyncGPUReadback.Request(output,bytes,0,completion);
        else {output.GetData(download,0,0,bytes/4);readbackCompleted=System.Diagnostics.Stopwatch.GetTimestamp();completed=true;}
        pending=true;
    }
    public void CompletePreparation()
    {
        var fence=AsyncGPUReadback.Request(output,4,0);fence.WaitForCompletion();
        if(fence.hasError)throw new InvalidOperationException("GPU audio preparation failed.");
        poseCursor=0;
    }
    void Complete(AsyncGPUReadbackRequest value)
    {
        failed=value.hasError;if(!failed){var data=value.GetData<float>();Unity.Collections.NativeArray<float>.Copy(data,download,data.Length);}
        readbackCompleted=System.Diagnostics.Stopwatch.GetTimestamp();completed=true;
    }
    public bool TryComplete(float[] pcm,bool wait=false)
    {
        if(!pending)throw new InvalidOperationException("No GPU audio submission is owned.");
        if(!completed){if(wait)request.WaitForCompletion();else request.Update();}if(!completed)return false;
        pending=false;if(failed)throw new InvalidOperationException("GPU audio readback failed.");
        double latency=(double)(readbackCompleted-readbackStarted)/System.Diagnostics.Stopwatch.Frequency;
        Diagnostics.readbacks++;Diagnostics.readbackSeconds+=latency;Diagnostics.maximumReadbackSeconds=Math.Max(Diagnostics.maximumReadbackSeconds,latency);
        Diagnostics.maximumConsumeDelaySeconds=Math.Max(Diagnostics.maximumConsumeDelaySeconds,TakeRender.Elapsed(readbackCompleted));
        if(download[0]!=0)throw new InvalidOperationException("GPU audio validation failed ("+download[0]+"): 1 invalid path, 2 missing source history, 3 non-finite audio, 4 invalid path grouping, 5 geometric group capacity mismatch.");
        ResponseSupportSamples=Math.Max(lateSupport,(int)download[1]);int length=requested*listeners*channels;
        uint responses=unchecked((uint)BitConverter.SingleToInt32Bits(download[2])),reused=unchecked((uint)BitConverter.SingleToInt32Bits(download[3]));
        Diagnostics.responseUpdates+=unchecked(responses-previousResponses);Diagnostics.reusedResponses+=unchecked(reused-previousReused);
        previousResponses=responses;previousReused=reused;
        uint filters=unchecked((uint)BitConverter.SingleToInt32Bits(download[6])),inputFfts=unchecked((uint)BitConverter.SingleToInt32Bits(download[7]));
        Diagnostics.materialFilters+=unchecked(filters-previousFilters);Diagnostics.inputFfts+=unchecked(inputFfts-previousInputFfts);
        previousFilters=filters;previousInputFfts=inputFfts;
        Diagnostics.activeGroups=BitConverter.SingleToInt32Bits(download[4]);Diagnostics.peakGroups=BitConverter.SingleToInt32Bits(download[5]);
        for(int i=0;i<length;i++){float value=download[Header+i];if(!float.IsFinite(value))throw new InvalidOperationException("Non-finite GPU audio.");pcm[i]=value;}
        return true;
    }
    public void Render(long sample,int count,float[] pcm) {QueueRender(sample,count);BeginReadback();TryComplete(pcm,true);}
    public void Dispose()
    {
        if(disposed)return;if(pending && !completed)request.WaitForCompletion();pending=false;disposed=true;
        DisposePath();foreach(var buffer in owned)buffer.Dispose();owned.Clear();
        commands?.Dispose();gateCommands?.Dispose();doneCommands?.Dispose();
        if(shader!=null){if(Application.isPlaying)UnityEngine.Object.Destroy(shader);else UnityEngine.Object.DestroyImmediate(shader);}
    }
}
