using System;
using UnityEngine;
using UnityEngine.Rendering;

// The scene of the hardware ray query (Geometry.hlsl RayQueryTrace): StaticTraceTree's merged triangles as one mesh in world space,
// one instance, in an acceleration structure the walk's kernels query in place (DXR 1.1 inline ray tracing, D3D12). Triangle k of the mesh
// is the k-th stored triangle of the merged tree, so the shader reads its primitive and normal from the node array exactly as the
// software tree does.
internal sealed class RayQueryScene : IDisposable
{
    public static bool Supported => SystemInfo.supportsInlineRayTracing;
    readonly RayTracingAccelerationStructure structure;
    Mesh mesh;
    Material material;
    public RayTracingAccelerationStructure Structure => structure;
    public int Rebuilds { get; private set; }
    public RayQueryScene()
    {
        structure = new RayTracingAccelerationStructure(new RayTracingAccelerationStructure.Settings
        {
            managementMode = RayTracingAccelerationStructure.ManagementMode.Manual,
            rayTracingModeMask = RayTracingAccelerationStructure.RayTracingModeMask.Everything,
            layerMask = 255
        });
    }
    public void Build(Vector3[] vertices)
    {
        structure.ClearInstances();
        if (mesh != null) UnityEngine.Object.DestroyImmediate(mesh);
        mesh = new Mesh { indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.HideAndDontSave };
        var indices = new int[vertices.Length];
        for (int i = 0; i < indices.Length; i++) indices[i] = i;
        mesh.vertices = vertices; mesh.SetIndices(indices, MeshTopology.Triangles, 0);
        material ??= new Material(Shader.Find("Hidden/InternalErrorShader")) { hideFlags = HideFlags.HideAndDontSave };
        var config = new RayTracingMeshInstanceConfig(mesh, 0, material) { subMeshFlags = RayTracingSubMeshFlags.Enabled | RayTracingSubMeshFlags.ClosestHitOnly };
        structure.AddInstance(config, Matrix4x4.identity);
        structure.Build();
        Rebuilds++;
    }
    public void Dispose()
    {
        structure.Dispose();
        if (mesh != null) UnityEngine.Object.DestroyImmediate(mesh);
        if (material != null) UnityEngine.Object.DestroyImmediate(material);
    }
}
