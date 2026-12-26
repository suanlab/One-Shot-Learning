"""별빛 슈터 (Star Shooter): 키보드로 우주선을 움직여 적을 쏘는 슈팅 게임.

조작: ← → ↑ ↓ 이동 · 스페이스 발사 · 엔터 시작
실행: uv run main.py   (웹: uv run pygbag . → 브라우저에서 localhost:8000)
#05 파이썬 게임 만들기 한번에 끝내기 · ⓒ 2027 SuanLab · All Rights Reserved
"""
import asyncio
import math
import random
from pathlib import Path

import pygame

WIDTH, HEIGHT = 480, 640          # 화면 크기 (픽셀)
FPS = 60                          # 1초에 그리는 횟수
BG = (10, 12, 30)                 # 배경색 (짙은 남색)
ASSETS = Path(__file__).parent / "assets"

# ---------------------------------------------------------------- 그림: 글자로 그리는 픽셀 아트
PALETTE = {"W": (235, 240, 255), "B": (90, 200, 255), "R": (255, 90, 90), "O": (255, 170, 60),
           "G": (120, 230, 120), "Y": (255, 220, 80), "P": (200, 120, 255)}
PLAYER_ART = ["....W....",
              "...WBW...",
              "...WBW...",
              "..WWBWW..",
              ".WWWWWWW.",
              "WWRWWWRWW",
              "W..O.O..W"]
ENEMY_ART = ["G.......G",
             ".G.GGG.G.",
             "..GGGGG..",
             ".GGRGRGG.",
             "GGGGGGGGG",
             "G.G...G.G"]
ITEM_ART = [".PPP.",
            "PPWPP",
            "PWWWP",
            "PPWPP",
            ".PPP."]


def pixel_art(rows, scale=4):
    """글자 그림을 확대한 Surface로 바꿉니다. '.'은 투명."""
    img = pygame.Surface((len(rows[0]) * scale, len(rows) * scale), pygame.SRCALPHA)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in PALETTE:
                img.fill(PALETTE[ch], (x * scale, y * scale, scale, scale))
    return img


class Silent:
    """소리를 낼 수 없을 때(파일이 없거나 오디오 장치가 없을 때) 대신 쓰는 가짜 소리"""
    def play(self):
        pass


def load_sound(name, volume=0.4):
    try:
        s = pygame.mixer.Sound(str(ASSETS / f"{name}.ogg"))   # 웹(pygbag)에서도 나오는 OGG
        s.set_volume(volume)
        return s
    except (pygame.error, FileNotFoundError):
        return Silent()


# ---------------------------------------------------------------- 등장인물: 스프라이트
class Player(pygame.sprite.Sprite):
    SPEED = 300          # 1초에 움직이는 픽셀
    COOLDOWN = 0.18      # 발사 간격(초)

    def __init__(self):
        super().__init__()
        self.image = pixel_art(PLAYER_ART)
        self.rect = self.image.get_rect(midbottom=(WIDTH // 2, HEIGHT - 30))
        self.pos = pygame.Vector2(self.rect.center)
        self.cool = 0.0
        self.shield = 0.0          # 다친 뒤 잠깐 무적
        self.triple = 0.0          # 아이템: 세 갈래 발사 남은 시간

    def update(self, dt, ctrl):
        move = pygame.Vector2(ctrl["right"] - ctrl["left"], ctrl["down"] - ctrl["up"])
        if move.length() > 0:
            move.scale_to_length(self.SPEED * dt)     # 대각선도 같은 빠르기
        self.pos += move
        self.pos.x = max(20, min(WIDTH - 20, self.pos.x))
        self.pos.y = max(HEIGHT // 2, min(HEIGHT - 30, self.pos.y))
        self.rect.center = round(self.pos.x), round(self.pos.y)
        self.cool = max(0.0, self.cool - dt)
        self.shield = max(0.0, self.shield - dt)
        self.triple = max(0.0, self.triple - dt)

    def shoot(self):
        """쏠 수 있으면 총알 목록을, 아직 쿨다운이면 빈 목록을 돌려줍니다."""
        if self.cool > 0:
            return []
        self.cool = self.COOLDOWN
        angles = (-12, 0, 12) if self.triple > 0 else (0,)
        return [Bullet(self.rect.midtop, a) for a in angles]


class Bullet(pygame.sprite.Sprite):
    SPEED = 620

    def __init__(self, pos, angle=0):
        super().__init__()
        self.image = pygame.Surface((4, 14))
        self.image.fill(PALETTE["Y"])
        self.rect = self.image.get_rect(midbottom=pos)
        self.pos = pygame.Vector2(self.rect.center)
        self.vel = pygame.Vector2(0, -self.SPEED).rotate(angle)

    def update(self, dt, *_):
        self.pos += self.vel * dt
        self.rect.center = round(self.pos.x), round(self.pos.y)
        if self.rect.bottom < 0:
            self.kill()                   # 화면 밖으로 나가면 지웁니다


class Enemy(pygame.sprite.Sprite):
    def __init__(self, level):
        super().__init__()
        self.image = pixel_art(ENEMY_ART)
        self.x0 = random.randint(30, WIDTH - 30)
        self.rect = self.image.get_rect(center=(self.x0, -20))
        self.y = float(self.rect.centery)
        self.speed = 110 + 22 * level + random.randint(0, 40)
        self.t = random.uniform(0, 6.28)

    def update(self, dt, *_):
        self.t += dt
        self.y += self.speed * dt
        self.rect.center = round(self.x0 + 40 * math.sin(self.t * 2)), round(self.y)   # 좌우로 흔들며 내려옴
        if self.rect.top > HEIGHT:
            self.kill()


class Item(pygame.sprite.Sprite):
    def __init__(self, pos):
        super().__init__()
        self.image = pixel_art(ITEM_ART)
        self.rect = self.image.get_rect(center=pos)
        self.y = float(self.rect.centery)

    def update(self, dt, *_):
        self.y += 140 * dt
        self.rect.centery = round(self.y)
        if self.rect.top > HEIGHT:
            self.kill()


class Spark(pygame.sprite.Sprite):
    """폭발 불꽃 하나: 사방으로 튀다가 사라집니다"""
    def __init__(self, pos):
        super().__init__()
        self.image = pygame.Surface((4, 4))
        self.image.fill(random.choice([PALETTE["O"], PALETTE["Y"], PALETTE["R"]]))
        self.rect = self.image.get_rect(center=pos)
        self.pos = pygame.Vector2(pos)
        self.vel = pygame.Vector2(random.uniform(60, 260), 0).rotate(random.uniform(0, 360))
        self.life = random.uniform(0.3, 0.6)

    def update(self, dt, *_):
        self.pos += self.vel * dt
        self.rect.center = round(self.pos.x), round(self.pos.y)
        self.life -= dt
        if self.life <= 0:
            self.kill()


def make_stars(n=70):
    """별: [x, y, 빠르기]. 빠른 별은 가깝고 밝게, 느린 별은 멀고 어둡게"""
    return [[random.uniform(0, WIDTH), random.uniform(0, HEIGHT), random.choice([40, 80, 160])] for _ in range(n)]


def draw_stars(screen, stars, dt):
    for s in stars:
        s[1] = (s[1] + s[2] * dt) % HEIGHT          # 아래로 흐르다 맨 위로 돌아옴
        c = 70 + s[2]
        size = 2 if s[2] > 100 else 1
        screen.fill((c, c, c + 20), (s[0], s[1], size, size))


def text(screen, msg, font, **where):
    """글자를 그려 where(예: center=(240, 320)) 자리에 붙입니다"""
    img = font.render(msg, True, PALETTE["W"])
    screen.blit(img, img.get_rect(**where))


# ---------------------------------------------------------------- 게임 전체: 상태 · 점수 · 레벨
class Game:
    ITEM_CHANCE = 0.08                                       # 적을 맞혔을 때 아이템이 나올 확률

    def __init__(self):
        self.font = pygame.font.Font(None, 30)
        self.big = pygame.font.Font(None, 64)
        self.sounds = {name: load_sound(name) for name in ("laser", "boom", "coin")}
        self.stars = make_stars()
        self.best = 0
        self.dt = 0.0
        self.state = "title"                                 # title → play → over → play …
        self.reset()

    def reset(self):
        self.player = Player()
        self.bullets, self.enemies, self.sparks = pygame.sprite.Group(), pygame.sprite.Group(), pygame.sprite.Group()
        self.items = pygame.sprite.Group()
        self.score, self.level, self.lives = 0, 1, 3
        self.spawn = 0.0                                     # 다음 적까지 남은 시간

    def update(self, dt, ctrl):
        self.dt = dt
        self.sparks.update(dt)
        if self.state != "play":                             # 시작 화면 · 게임 끝: 엔터만 기다림
            if ctrl["start"]:
                self.reset()
                self.state = "play"
            return
        self.player.update(dt, ctrl)                         # 1) 입력에 따라 움직이기
        if ctrl["fire"]:
            shots = self.player.shoot()
            if shots:
                self.bullets.add(shots)
                self.sounds["laser"].play()
        self.spawn -= dt                                     # 2) 적 만들기: 레벨이 오를수록 자주
        if self.spawn <= 0:
            self.enemies.add(Enemy(self.level))
            self.spawn = max(0.25, 0.9 - 0.08 * (self.level - 1))
        self.bullets.update(dt)
        self.enemies.update(dt)
        self.items.update(dt)
        for enemy in pygame.sprite.groupcollide(self.enemies, self.bullets, True, True):   # 3) 충돌
            self.on_kill(enemy)
        if pygame.sprite.spritecollide(self.player, self.items, True):
            self.player.triple = 8.0                         # 아이템: 8초 동안 세 갈래 발사
            self.sounds["coin"].play()
        if self.player.shield == 0 and pygame.sprite.spritecollide(
                self.player, self.enemies, True, pygame.sprite.collide_mask):
            self.explode(self.player.rect.center)
            self.lives -= 1
            self.player.shield = 1.5                         # 1.5초 무적
            if self.lives == 0:
                self.best = max(self.best, self.score)
                self.state = "over"

    def on_kill(self, enemy):
        """적을 맞혔을 때: 폭발 · 점수 · 레벨 · 가끔 아이템"""
        self.explode(enemy.rect.center)
        self.score += 10
        self.level = 1 + self.score // 200                   # 200점마다 레벨 업
        if random.random() < self.ITEM_CHANCE:
            self.items.add(Item(enemy.rect.center))

    def explode(self, pos):
        self.sparks.add(Spark(pos) for _ in range(14))
        self.sounds["boom"].play()

    def draw(self, screen):
        screen.fill(BG)
        draw_stars(screen, self.stars, self.dt)
        if self.state == "play":
            self.items.draw(screen)
            self.bullets.draw(screen)
            self.enemies.draw(screen)
            if int(self.player.shield * 10) % 2 == 0:       # 무적일 때는 깜박입니다
                screen.blit(self.player.image, self.player.rect)
        self.sparks.draw(screen)
        text(screen, f"SCORE {self.score}", self.font, topleft=(12, 10))         # 점수판 (HUD)
        text(screen, f"LEVEL {self.level}", self.font, midtop=(WIDTH // 2, 10))
        text(screen, "LIVES " + "*" * self.lives, self.font, topright=(WIDTH - 12, 10))
        if self.state == "title":
            text(screen, "STAR SHOOTER", self.big, center=(WIDTH // 2, HEIGHT // 2 - 40))
            text(screen, "PRESS ENTER", self.font, center=(WIDTH // 2, HEIGHT // 2 + 20))
        elif self.state == "over":
            text(screen, "GAME OVER", self.big, center=(WIDTH // 2, HEIGHT // 2 - 40))
            text(screen, f"BEST {self.best} - ENTER TO RETRY", self.font, center=(WIDTH // 2, HEIGHT // 2 + 20))


def read_controls(keys):
    """키보드 상태를 게임이 쓰는 이름표로 바꿉니다 (게임 코드는 키보드를 몰라도 됩니다)"""
    return {"left": keys[pygame.K_LEFT], "right": keys[pygame.K_RIGHT],
            "up": keys[pygame.K_UP], "down": keys[pygame.K_DOWN],
            "fire": keys[pygame.K_SPACE], "start": keys[pygame.K_RETURN]}


async def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Star Shooter")
    clock = pygame.time.Clock()
    game = Game()
    running = True
    while running:                                  # 게임 루프: 입력 → 갱신 → 그리기
        dt = clock.tick(FPS) / 1000                 # 지난 프레임부터 흐른 시간(초)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        game.update(dt, read_controls(pygame.key.get_pressed()))
        game.draw(screen)
        pygame.display.flip()
        await asyncio.sleep(0)                      # 웹(pygbag)에서 브라우저에 차례를 넘깁니다
    pygame.quit()


if __name__ == "__main__":
    asyncio.run(main())
