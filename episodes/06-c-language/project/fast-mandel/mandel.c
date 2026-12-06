// 망델브로 집합: 점마다 몇 번 만에 발산하는지 세어 out에 적습니다
void mandelbrot(int w, int h, int max_iter, int *out) {
    #pragma omp parallel for schedule(dynamic)       // -fopenmp로 컴파일하면 코어 여러 개로
    for (int py = 0; py < h; py++) {
        for (int px = 0; px < w; px++) {
            double x0 = -2.2 + 3.0 * px / w, y0 = -1.2 + 2.4 * py / h;
            double x = 0, y = 0;
            int n = 0;
            while (x * x + y * y <= 4.0 && n < max_iter) {     // 반지름 2를 넘으면 발산
                double xt = x * x - y * y + x0;
                y = 2 * x * y + y0;
                x = xt;
                n++;
            }
            out[py * w + px] = n;
        }
    }
}
