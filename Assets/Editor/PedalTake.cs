using System;
using System.IO;
using UnityEditor;

// Re-authenticates a take whose source clip was replaced on disk (docs/benchmarks/room-modes-default-2026-12-01/pedal.py):
// -pedalTake DIR names the take, whose clip-0.f32 is the new PCM; its manifest gets the clip's new hash and scene hash.
public static class PedalTake
{
    public static void Rewrite()
    {
        var args = Environment.GetCommandLineArgs();
        string directory = args[Array.IndexOf(args, "-pedalTake") + 1];
        var manifest = AcousticTake.ReadManifest(directory);
        var clip = manifest.scene.clips[0];
        clip.name = "Organ pedal";
        clip.sha256 = AcousticTake.HashFile(Path.Combine(directory, clip.file));
        manifest.sceneHash = AcousticTake.SceneHash(manifest.scene, manifest.version);
        File.WriteAllText(Path.Combine(directory, "take.json"), UnityEngine.JsonUtility.ToJson(manifest, true));
        EditorApplication.Exit(0);
    }
}
