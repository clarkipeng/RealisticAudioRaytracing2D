using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public partial class TakeChecks
{
    // The hardware ray query answers the walk's scene queries (closest hit, any hit) as the software tree does: the Church's own
    // triangles, rays that start near and on its surfaces (the walk's own starts: a bounce's hit point, a sampled point near a wall),
    // every one compared. A ray the two traversals answer with different triangles must be at an exact tie (the same distance,
    // an edge shared by two triangles); a different distance or a hit against a miss fails.
    [Test, Category("GPU"), Category("Methods")]
    public void RayQueryHitsMatchTheSoftwareTreeInTheChurch()
    {
        var shader = RequireGpu();
        if (!SystemInfo.supportsInlineRayTracing) Assert.Ignore("Requires inline ray tracing (D3D12).");
        var compare = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/Tests/Editor/RayQueryCompare.compute");
        Assert.That(compare, Is.Not.Null);
        string path = Path.Combine(directory, "church-rayquery");
        var scene = EditorSceneManager.OpenPreviewScene("Assets/Scenes/Church.unity");
        try
        {
            var session = scene.GetRootGameObjects().SelectMany(r => r.GetComponentsInChildren<SceneSession>()).Single();
            session.InitializeSimulation(); var manager = session.manager; manager.monitorLive = false;
            SceneRecording inputs = null;
            manager.RecordingStarted += p => inputs = new SceneRecording(session, p);
            manager.RecordingObserved += s => inputs.Observe(s, session.Tick);
            manager.RecordingFinalizing += _ => inputs.Complete(true);
            manager.BeginTakeRecording(path);
            for (int i = 0; i < 20; i++) { inputs.BeforeTick(session.Tick, default, Time.fixedDeltaTime); session.Step(default, Time.fixedDeltaTime); manager.CaptureSimulationObservation(); }
            manager.CaptureSimulationObservation(true);
        }
        finally { EditorSceneManager.ClosePreviewScene(scene); }
        using var take = AcousticTake.Open(path);
        var churchScene = take.Metadata.scene; var geometry = take.Geometry;
        var state = new AcousticTake.State[churchScene.objects.Length]; take.ReadStoredFrame(0, state);
        TestContext.WriteLine($"Church: {churchScene.objects.Length} objects, {geometry.Length} triangles");
        Assert.That(geometry.Length, Is.GreaterThan(10000), "the Church's own geometry");

        var settings = ControlSettings(TakeRender.Method.Path, 2048, .25f);
        settings.transport = TakeRender.Transport.Raytraced; settings.synthesis = TakeRender.Synthesis.Spectral; settings.listenerOutput = TakeRender.ListenerOutput.Binaural;
        settings.audioBackend = TakeRender.AudioBackend.Gpu; settings.pathPersistent = true; settings.pathPopulation = 8192; settings.useRayQuery = true;
        settings.responseStepSamples = 256; settings.fftSize = 256; settings.spectralHop = 64; settings.transitionSamples = 64; settings.maximumResponsesPerBatch = 1;
        using var solver = new TransportSolver(churchScene, geometry, settings, shader, 1, take.Metadata.sampleRate, false, methodAudio: true);
        solver.UploadScene(state);
        Assert.That(solver.Method.RayQueryActive, "nothing in the Church has moved: the ray query holds the whole scene");

        // The rays: from points near the surfaces (a random triangle's centre, offset along its normal by up to 3 m) in uniform directions,
        // then from the first batch's hit points in new directions (the walk's bounces start on a surface).
        var random = new System.Random(93117);
        float Uniform() => (float)random.NextDouble();
        Vector3 Direction() { float z = 2 * Uniform() - 1, a = 2 * Mathf.PI * Uniform(), r = Mathf.Sqrt(1 - z * z); return new Vector3(r * Mathf.Cos(a), r * Mathf.Sin(a), z); }
        const int count = 1 << 18;
        var first = new Vector4[2 * count];
        for (int i = 0; i < count; i++)
        {
            var g = geometry[random.Next(geometry.Length)]; var pose = state[g.objectIndex];
            Vector3 a = pose.position + pose.rotation * g.a, b = pose.position + pose.rotation * g.b, c = pose.position + pose.rotation * g.c;
            Vector3 normal = Vector3.Cross(b - a, c - a).normalized, origin = (a + b + c) / 3 + normal * (Uniform() < .5f ? Uniform() * 3 : (Uniform() - .5f) * .01f);
            float limit = i % 3 == 0 ? 1e4f : .1f + Uniform() * 40;
            first[2 * i] = new Vector4(origin.x, origin.y, origin.z, limit);
            Vector3 d = Direction(); first[2 * i + 1] = new Vector4(d.x, d.y, d.z, i % 4 == 3 ? 1 : 0);
        }
        var software = Run(compare, "Software", solver, first, count, false);
        var hardware = Run(compare, "RayQuery", solver, first, count, true);
        var second = new Vector4[2 * count];
        for (int i = 0; i < count; i++)
        {
            Vector4 o = first[2 * i], d = first[2 * i + 1], r = software[2 * i];
            if (d.w != 0 || r.z == 0) { second[2 * i] = new Vector4(0, 0, 0, 1); second[2 * i + 1] = new Vector4(0, 1, 0, 0); continue; } // (a placeholder ray: both answer it)
            Vector3 p = (Vector3)o + (Vector3)d * r.y, n = software[2 * i + 1], w = Direction(); if (Vector3.Dot(w, n) < 0) w = -w;
            second[2 * i] = new Vector4(p.x, p.y, p.z, 1e4f); second[2 * i + 1] = new Vector4(w.x, w.y, w.z, 0);
        }
        var softwareBounce = Run(compare, "Software", solver, second, count, false);
        var hardwareBounce = Run(compare, "RayQuery", solver, second, count, true);

        int hits = 0, ties = 0, bad = 0; double worst = 0;
        void Compare(string kind, Vector4[] rays, Vector4[] expected, Vector4[] actual)
        {
            int kindHits = 0, kindTies = 0, kindBad = 0; double kindWorst = 0;
            for (int i = 0; i < count; i++)
            {
                Vector4 e = expected[2 * i], a = actual[2 * i]; bool any = rays[2 * i + 1].w != 0;
                if (e.z != a.z) { kindBad++; if (kindBad <= 5) TestContext.WriteLine($"{kind} {i}: software {(e.z != 0 ? "hit" : "miss")}, ray query {(a.z != 0 ? "hit" : "miss")}, origin {rays[2 * i]} direction {rays[2 * i + 1]}, distances {e.y} {a.y}"); continue; }
                if (e.z == 0) continue;
                kindHits++;
                if (any) continue;
                double difference = Math.Abs(e.y - a.y), tolerance = 2e-5 * (1 + e.y); kindWorst = Math.Max(kindWorst, difference / (1 + e.y));
                if (difference > tolerance) { kindBad++; if (kindBad <= 5) TestContext.WriteLine($"{kind} {i}: distance {e.y} against {a.y}, triangles {BitConverter.SingleToInt32Bits(e.x)} against {BitConverter.SingleToInt32Bits(a.x)}"); continue; }
                if (BitConverter.SingleToInt32Bits(e.x) != BitConverter.SingleToInt32Bits(a.x)) { kindTies++; continue; }
                if (Vector3.Distance((Vector3)expected[2 * i + 1], (Vector3)actual[2 * i + 1]) > 1e-6f) kindBad++;
            }
            TestContext.WriteLine($"{kind}: {count} rays, {kindHits} hits, {kindTies} ties on another triangle, {kindBad} different; worst relative distance difference {kindWorst:E2}");
            hits += kindHits; ties += kindTies; bad += kindBad; worst = Math.Max(worst, kindWorst);
        }
        Compare("fresh", first, software, hardware);
        Compare("bounce", second, softwareBounce, hardwareBounce);
        Assert.That(hits, Is.GreaterThan(100000), "the rays hit the Church");
        Assert.That(bad, Is.Zero, "the ray query's hits are the software tree's: the same hit or miss and the same distance");
        Assert.That(ties, Is.LessThanOrEqualTo(hits / 1000), "different triangles only where the distance ties");
    }
    static Vector4[] Run(ComputeShader compare, string kernelName, TransportSolver solver, Vector4[] rays, int count, bool rayQuery)
    {
        int kernel = compare.FindKernel(kernelName);
        using var input = new ComputeBuffer(rays.Length, 16); using var output = new ComputeBuffer(rays.Length, 16);
        input.SetData(rays);
        solver.BindScene(compare, kernel);
        if (rayQuery) solver.Method.BindRayQuery(compare, kernel);
        compare.SetBuffer(kernel, "QueryRays", input); compare.SetBuffer(kernel, "QueryResults", output); compare.SetInt("QueryCount", count);
        compare.Dispatch(kernel, (count + 63) / 64, 1, 1);
        var results = new Vector4[rays.Length]; output.GetData(results);
        return results;
    }
}
