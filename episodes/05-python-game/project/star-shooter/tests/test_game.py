"""star-shooter: 창 없이(더미 화면) 그림 만들기 · 총알 · 적 · 충돌을 확인합니다."""
import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
pygame = pytest.importorskip("pygame")

import main  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def screen():
    pygame.init()
    s = pygame.display.set_mode((480, 640))
    yield s
    pygame.quit()


def test_pixel_art_size():
    img = main.pixel_art(main.PLAYER_ART, scale=4)
    assert img.get_size() == (len(main.PLAYER_ART[0]) * 4, len(main.PLAYER_ART) * 4)


def test_bullet_moves_up_and_dies_offscreen():
    b = main.Bullet((240, 600))
    y0 = b.rect.centery
    b.update(0.1)
    assert b.rect.centery < y0
    group = pygame.sprite.Group(b)
    for _ in range(200):
        group.update(0.1)
    assert len(group) == 0


def test_bullet_hits_enemy():
    e = main.Enemy(1)
    b = main.Bullet(e.rect.center)
    assert pygame.sprite.collide_rect(b, e)
