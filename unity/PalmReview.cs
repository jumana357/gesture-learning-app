// Palm AR review. Put this file in the Unity project's Assets folder, open a new empty scene, press Play.
// Nothing to drag or set up: the script builds the screen by itself.
using System;
using System.Net.Http;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.UI;

public class PalmReview : MonoBehaviour
{
    const string Url = "http://127.0.0.1:8000/ar.json";

    [Serializable]
    class View { public bool active; public bool open; public float x; public float y; public string title; public string body; public string image; }

    RawImage video;
    AspectRatioFitter fitter;
    RectTransform board;
    Text title, body, message;
    Texture2D picture;
    bool running = true;

    [RuntimeInitializeOnLoadMethod]
    static void AutoStart() { new GameObject("PalmReview").AddComponent<PalmReview>(); }

    void Start()
    {
        Application.runInBackground = true;     // keep updating while the browser is in front
        var canvas = new GameObject("Canvas", typeof(Canvas), typeof(CanvasScaler));
        canvas.GetComponent<Canvas>().renderMode = RenderMode.ScreenSpaceOverlay;
        var scaler = canvas.GetComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1280, 720);
        scaler.matchWidthOrHeight = 1;

        video = New<RawImage>("Video", canvas.transform);
        video.color = Color.black;
        fitter = video.gameObject.AddComponent<AspectRatioFitter>();
        fitter.aspectMode = AspectRatioFitter.AspectMode.FitInParent;
        fitter.aspectRatio = 4f / 3f;

        var back = New<Image>("Board", video.transform);
        back.color = new Color(0.05f, 0.1f, 0.3f, 0.92f);
        board = back.rectTransform;
        board.pivot = new Vector2(0.5f, 0f);
        board.sizeDelta = new Vector2(540, 340);

        title = Label(board, 26, new Color(0.62f, 0.83f, 1f));
        Place(title.rectTransform, 0.8f, 1f);
        body = Label(board, 24, Color.white);
        Place(body.rectTransform, 0f, 0.8f);
        board.gameObject.SetActive(false);

        message = Label(canvas.transform, 30, Color.white);
        Place(message.rectTransform, 0f, 0.15f);

        picture = new Texture2D(2, 2);
        Poll();
    }

    async void Poll()
    {
        using (var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) })
        {
            while (running)
            {
                try
                {
                    var json = await http.GetStringAsync(Url);
                    if (!running) return;
                    Show(JsonUtility.FromJson<View>(json));
                }
                catch (Exception)
                {
                    if (!running) return;
                    message.text = "Start server.py and swipe.py";
                    board.gameObject.SetActive(false);
                }
                await Task.Delay(60);
            }
        }
    }

    void Show(View v)
    {
        if (v.active && !string.IsNullOrEmpty(v.image))
        {
            picture.LoadImage(Convert.FromBase64String(v.image));
            video.texture = picture;
            video.color = Color.white;
            fitter.aspectRatio = (float)picture.width / picture.height;
        }
        message.text = !v.active ? "Finish the quiz to review your answers" : v.open ? "" : "Show your open palm";
        board.gameObject.SetActive(v.open);
        if (!v.open) return;

        title.text = v.title;
        body.text = v.body;

        // put the board above the palm, but keep all of it inside the picture
        Vector2 size = video.rectTransform.rect.size;
        float halfW = board.sizeDelta.x / 2f / size.x;
        float h = board.sizeDelta.y / size.y;
        float x = Mathf.Clamp(v.x, halfW, Mathf.Max(halfW, 1f - halfW));
        float y = Mathf.Clamp(1f - v.y + 0.08f, 0f, Mathf.Max(0f, 1f - h));
        board.anchorMin = board.anchorMax = new Vector2(x, y);
        board.anchoredPosition = Vector2.zero;
    }

    void OnDestroy() { running = false; }

    static T New<T>(string name, Transform parent) where T : Component
    {
        var go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);
        return go.AddComponent<T>();
    }

    static Text Label(Transform parent, int size, Color color)
    {
        var t = New<Text>("Text", parent);
        t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        t.fontSize = size;
        t.color = color;
        t.alignment = TextAnchor.MiddleCenter;
        t.resizeTextForBestFit = true;
        t.resizeTextMinSize = 14;
        t.resizeTextMaxSize = size;
        return t;
    }

    static void Place(RectTransform r, float bottom, float top)
    {
        r.anchorMin = new Vector2(0f, bottom);
        r.anchorMax = new Vector2(1f, top);
        r.offsetMin = new Vector2(16, 6);
        r.offsetMax = new Vector2(-16, -6);
    }
}
