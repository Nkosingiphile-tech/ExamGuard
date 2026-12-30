using System.Text;
using ExamGuard;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;

var builder = WebApplication.CreateBuilder(args);
builder.WebHost.UseUrls("http://localhost:5000");

builder.Services.AddSignalR();
builder.Services.AddSingleton<ExamMonitorService>();

var app = builder.Build();

app.UseDefaultFiles();
app.UseStaticFiles();

app.MapHub<ExamHub>("/examHub");

app.MapGet("/api/status", (ExamMonitorService monitor) => Results.Ok(monitor.GetSnapshot()));

app.MapPost("/api/camera/start", async (StartCameraRequest req, ExamMonitorService monitor) =>
{
    var (ok, message) = await monitor.StartAsync(req.Source ?? "0");
    return ok ? Results.Ok(new { message }) : Results.BadRequest(new { message });
});

app.MapPost("/api/camera/stop", async (ExamMonitorService monitor) =>
{
    await monitor.StopAsync();
    return Results.Ok(new { message = "Monitoring stopped." });
});

app.MapPost("/api/settings", (MonitorSettings settings, ExamMonitorService monitor) =>
{
    monitor.UpdateSettings(settings);
    return Results.Ok(monitor.GetSnapshot());
});

app.MapPost("/api/alerts/clear", (ExamMonitorService monitor) =>
{
    monitor.ClearAlerts();
    return Results.Ok();
});

app.MapGet("/video-feed", async (HttpContext ctx, ExamMonitorService monitor, CancellationToken ct) =>
{
    ctx.Response.Headers.CacheControl = "no-cache, no-store, must-revalidate";
    ctx.Response.Headers.Pragma = "no-cache";
    ctx.Response.ContentType = "multipart/x-mixed-replace; boundary=frame";

    byte[] crlf = Encoding.ASCII.GetBytes("\r\n");
    long lastVersion = -1;

    while (!ct.IsCancellationRequested)
    {
        var (jpeg, version) = monitor.GetLatestFrame();
        if (jpeg != null && version != lastVersion)
        {
            lastVersion = version;
            byte[] header = Encoding.ASCII.GetBytes(
                $"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {jpeg.Length}\r\n\r\n");

            await ctx.Response.Body.WriteAsync(header, ct);
            await ctx.Response.Body.WriteAsync(jpeg, ct);
            await ctx.Response.Body.WriteAsync(crlf, ct);
            await ctx.Response.Body.FlushAsync(ct);
        }
        else
        {
            await Task.Delay(25, ct);
        }
    }
});

Console.WriteLine("================================================");
Console.WriteLine("  ExamGuard Proctoring Console (Offline Server) ");
Console.WriteLine("  Open in browser: http://localhost:5000        ");
Console.WriteLine("  Press Ctrl+C here to shut down.               ");
Console.WriteLine("================================================");

app.Run();

public sealed record StartCameraRequest(string? Source);