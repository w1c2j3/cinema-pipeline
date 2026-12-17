"""First-class Worldview + Personality + Appearance input schemas (WorldBible)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from schemas.assets import (
    AssetKind,
    AssetRegistry,
    AudioAsset,
    CharacterAsset,
    SceneAsset,
    StyleAsset,
    compute_canonical_sha256,
)

if TYPE_CHECKING:
    from ingestion.zero_track import CreativeBrief


class WorldviewSpec(BaseModel):
    """Macro world setting, visual rules, and grading tone."""

    world_name: str = Field(..., min_length=1)
    era_and_setting: str = Field(..., min_length=1)
    power_or_tech_rules: str = Field(default="")
    visual_tone: str = Field(default="high-contrast neon cel-shaded anime")
    color_palette_hex: List[str] = Field(default_factory=lambda: ["#121826", "#E63946", "#38BDF8"])
    forbidden_elements: str = Field(default="photorealistic, 3d cgi, watermark, blurry")
    lut_preset: str = Field(default="anime_cel_neutral")
    bgm_preset: str = Field(default="bgm_cyber_rain")
    training_lighting_palette: List[str] = Field(default_factory=list)


class CharacterPersonality(BaseModel):
    """Behavioral, dialogue, and TTS vocal emotion profile."""

    archetype: str = Field(..., min_length=1)
    traits: List[str] = Field(default_factory=list)
    speech_style: str = Field(default="concise and decisive")
    default_emotion: str = Field(default="calm")
    voice_language: str = Field(default="zh-CN")
    voice_preset: str = Field(default="zh-CN-XiaoxiaoNeural")


class CharacterAppearance(BaseModel):
    """Canonical visual appearance for LoRA dataset generation & keyframe locking."""

    gender_tag: str = Field(default="1girl")
    hair: str = Field(..., min_length=1)
    eyes: str = Field(..., min_length=1)
    outfit: str = Field(..., min_length=1)
    distinctive_marks: str = Field(default="")
    palette_hex: List[str] = Field(default_factory=list)


class CharacterProfile(BaseModel):
    """Complete character definition fusing identity, personality, and visual anchor."""

    character_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    trigger_token: Optional[str] = None
    personality: CharacterPersonality
    appearance: CharacterAppearance
    lora_path: Optional[str] = None

    def resolved_trigger(self) -> str:
        if self.trigger_token:
            return self.trigger_token
        suffix = self.character_id.removeprefix("char_")
        return f"ch_{suffix}"

    def build_prompt_anchor(self) -> str:
        trig = self.resolved_trigger()
        parts = [
            trig,
            self.appearance.gender_tag,
            self.appearance.hair,
            self.appearance.eyes,
            self.appearance.outfit,
            self.appearance.distinctive_marks,
        ]
        return ", ".join(p.strip() for p in parts if p and p.strip())


class SceneSpec(BaseModel):
    """Canonical location specification inside the WorldBible."""

    scene_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    environment: str = Field(..., min_length=1)
    lighting: str = Field(default="dramatic cel rim light")
    time_of_day: str = Field(default="night")


class WorldBible(BaseModel):
    """Top-level creative input compiling Worldview + Characters + Scenes into Global Assets + Brief."""

    worldview: WorldviewSpec
    characters: List[CharacterProfile] = Field(..., min_length=1)
    scenes: List[SceneSpec] = Field(..., min_length=1)
    story_seed: str = Field(..., min_length=5)
    target_platform: str = Field(default="horizontal_anime_16_9")
    target_duration_sec: int = Field(default=16, ge=6, le=600)

    def compile_to_assets_and_brief(
        self,
        assets_dir: Path | str,
        project_id: str,
        title: str,
        *,
        project_snapshot_dir: Optional[Path | str] = None,
        conflict_policy: Literal["overwrite", "keep_existing", "error"] = "overwrite",
        persist_global: bool = True,
    ) -> tuple[AssetRegistry, CreativeBrief]:
        """Register all characters/scenes/style into `AssetRegistry` and emit a Track-3 `CreativeBrief`.

        If `<assets_dir>/registry.json` already exists, loads and merges into it
        without re-initializing or overwriting existing custom assets.
        """
        from assets.bootstrap import (
            bootstrap_global_assets,
            write_chronolith_35mm_fma_lut,
            write_chronolith_winter_bgm_wav,
            write_neutral_anime_cube_lut,
        )
        from ingestion.zero_track import CreativeBrief
        from schemas.assets import compute_sha256_bytes

        assets_root = Path(assets_dir)
        for sub in ("characters", "scenes", "styles", "audio_bank"):
            (assets_root / sub).mkdir(parents=True, exist_ok=True)

        if (assets_root / "registry.json").exists():
            base_reg = AssetRegistry.load_from_dir(assets_root)
        else:
            base_reg = bootstrap_global_assets(assets_root, overwrite=False)
        reg = base_reg.model_copy(deep=True)

        def _register_entry(bucket: dict, asset_id: str, asset: object, kind_label: str) -> None:
            if asset_id in bucket:
                if conflict_policy == "error" and bucket[asset_id] != asset:
                    raise ValueError(
                        f"Asset ID conflict for {kind_label} '{asset_id}' in {assets_root}"
                    )
                if conflict_policy == "keep_existing":
                    return
            bucket[asset_id] = asset

        # Register world-specific atmospheric BGM if requested
        if self.worldview.bgm_preset == "bgm_chronolith_winter":
            bgm_wav = assets_root / "audio_bank" / "bgm_chronolith_winter_90s.wav"
            if bgm_wav.exists():
                bgm_sha = compute_sha256_bytes(bgm_wav.read_bytes())
            else:
                bgm_sha = write_chronolith_winter_bgm_wav(bgm_wav, duration_ms=90000)
            _register_entry(
                reg.audio,
                "bgm_chronolith_winter",
                AudioAsset(
                    id="bgm_chronolith_winter",
                    kind=AssetKind.BGM,
                    path=str(bgm_wav),
                    duration_ms=90000,
                    bpm=72.0,
                    mood="melancholic_industrial_winter",
                    sha256=bgm_sha,
                ),
                "audio",
            )

        # Derive a project/world style referencing the world's chosen LUT preset
        default_style = reg.styles.get("style_anime_cel_v1")
        default_neg_prompt = (
            default_style.negative_prompt
            if default_style is not None
            else "photorealistic, 3d cgi, plastic skin, extra fingers, distorted face, lowres, watermark"
        )
        project_slug = project_id.replace("/", "_")
        world_style_id = f"style_{project_slug}"
        if self.worldview.lut_preset == "chronolith_35mm_fma":
            custom_lut = assets_root / "styles" / "chronolith_35mm_fma.cube"
            if custom_lut.exists():
                lut_sha = compute_sha256_bytes(custom_lut.read_bytes())
            else:
                lut_sha = write_chronolith_35mm_fma_lut(custom_lut, size=17)
            lut_path = str(custom_lut)
        elif default_style is not None:
            lut_path = default_style.lut_path
            lut_sha = default_style.sha256
        else:
            neutral_lut = assets_root / "styles" / "anime_cel_neutral.cube"
            if neutral_lut.exists():
                lut_sha = compute_sha256_bytes(neutral_lut.read_bytes())
            else:
                lut_sha = write_neutral_anime_cube_lut(neutral_lut, size=17)
            lut_path = str(neutral_lut)

        world_style = StyleAsset(
            id=world_style_id,
            name=f"{self.worldview.world_name} Cel Style",
            version="1.0.0",
            sha256=lut_sha,
            lut_path=lut_path,
            base_model_family="wan2.2-ti2v-5b",
            default_fps=24,
            anime_cadence="on_twos_24fps",
            prompt_prefix=f"masterpiece, {self.worldview.visual_tone}",
            negative_prompt=f"{default_neg_prompt}, {self.worldview.forbidden_elements}",
        )
        _register_entry(reg.styles, world_style_id, world_style, "style")

        for ch in self.characters:
            lora_file = ch.lora_path or str(
                assets_root / "characters" / f"lora_{ch.resolved_trigger()}.safetensors"
            )
            c_asset = CharacterAsset(
                id=ch.character_id,
                name=ch.name,
                version="1.0.0",
                reference_images=[],
                lora_path=lora_file,
                voice_id=ch.personality.voice_preset,
                palette_hex=ch.appearance.palette_hex or self.worldview.color_palette_hex,
                prompt_anchor=ch.build_prompt_anchor(),
            )
            c_asset.sha256 = compute_canonical_sha256(c_asset.model_dump(exclude={"sha256"}))
            _register_entry(reg.characters, ch.character_id, c_asset, "character")

        for sc in self.scenes:
            s_asset = SceneAsset(
                id=sc.scene_id,
                name=sc.name,
                version="1.0.0",
                lighting=sc.lighting,
                time_of_day=sc.time_of_day,
                prompt_anchor=sc.environment,
            )
            s_asset.sha256 = compute_canonical_sha256(s_asset.model_dump(exclude={"sha256"}))
            _register_entry(reg.scenes, sc.scene_id, s_asset, "scene")

        if persist_global:
            reg.save_to_dir(assets_root)
        if project_snapshot_dir is not None:
            reg.save_to_dir(project_snapshot_dir)

        protagonist_id = self.characters[0].character_id
        antagonist_id = self.characters[1].character_id if len(self.characters) > 1 else protagonist_id
        primary_scene = self.scenes[0].scene_id
        secondary_scene = self.scenes[1].scene_id if len(self.scenes) > 1 else primary_scene

        brief = CreativeBrief(
            project_id=project_id,
            title=title,
            idea=self.story_seed,
            genre=self.worldview.world_name,
            target_platform=self.target_platform,
            target_duration_sec=self.target_duration_sec,
            protagonist_id=protagonist_id,
            antagonist_id=antagonist_id,
            primary_scene_id=primary_scene,
            secondary_scene_id=secondary_scene,
            bgm_asset_id=self.worldview.bgm_preset,
        )
        return reg, brief


def create_default_demo_world_bible() -> WorldBible:
    """Create a complete demo WorldBible for automated end-to-end training & rendering."""
    return WorldBible(
        worldview=WorldviewSpec(
            world_name="Neon Shrine Chronicles",
            era_and_setting="near-future cyberpunk Tokyo where ancient spirit shrines sit atop neon skyscrapers",
            power_or_tech_rules="cybernetic exorcist blades powered by resonance circuits",
            visual_tone="high-budget anime movie frame, crisp cel shading, dramatic rain reflections, vibrant rim lighting",
            color_palette_hex=["#131A2A", "#E63946", "#38BDF8", "#F1F5F9"],
        ),
        characters=[
            CharacterProfile(
                character_id="char_akira",
                name="Akira Kurosawa",
                trigger_token="ch_akira",
                personality=CharacterPersonality(
                    archetype="calm_exorcist",
                    traits=["stoic", "analytical", "protective"],
                    speech_style="short clipped tactical sentences",
                    default_emotion="determined",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-XiaoyiNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1girl",
                    hair="short silver-white spiky bob hair, windswept bangs",
                    eyes="sharp glowing amber eyes",
                    outfit="dark navy techwear trench coat with crimson inner lining and silver collar buckle",
                    distinctive_marks="thin glowing cyan circuit scar on left cheek",
                    palette_hex=["#1B2438", "#D9383A", "#E6ECF5"],
                ),
            ),
            CharacterProfile(
                character_id="char_ren",
                name="Ren Tachibana",
                trigger_token="ch_ren",
                personality=CharacterPersonality(
                    archetype="cynical_rival",
                    traits=["cold", "sharp-tongued", "relentless"],
                    speech_style="composed mocking tone",
                    default_emotion="cold",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-YunxiNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1boy",
                    hair="jet black undercut hair, sharp bangs",
                    eyes="piercing ice-cyan eyes",
                    outfit="charcoal tactical combat jacket with glowing cyan high collar",
                    distinctive_marks="black fingerless gloves",
                    palette_hex=["#1F2429", "#28D7E5", "#A8B8C8"],
                ),
            ),
        ],
        scenes=[
            SceneSpec(
                scene_id="scene_neon_rooftop",
                name="Neon Rooftop Rain",
                environment="rain-soaked cyberpunk skyscraper rooftop at midnight, glowing holographic billboards in mist, wet puddles",
                lighting="cyan and magenta neon backlight, sharp raindrop highlights",
                time_of_day="midnight_rain",
            ),
            SceneSpec(
                scene_id="scene_shrine_alley",
                name="Lantern Shrine Alley",
                environment="foggy stone alleyway beside an ancient red torii gate, hanging paper lanterns, wet cobblestones",
                lighting="warm amber lantern glow against deep indigo shadows",
                time_of_day="dusk",
            ),
        ],
        story_seed="Two cybernetic exorcists confront each other on a rainy neon rooftop before crossing blades into a lantern-lit spirit alley",
        target_platform="horizontal_anime_16_9",
        target_duration_sec=14,
    )


def create_chronolith_world_bible() -> WorldBible:
    """Create the approved Fullmetal-Alchemist-textured 35mm Chronolith WorldBible."""
    return WorldBible(
        worldview=WorldviewSpec(
            world_name="铭晶纪年 · Chronolith Chronicles",
            era_and_setting=(
                "wasteland industrial alternative medieval Europe, masonry arches bolted with rusted steam trusses, "
                "brass gears and steam trains, snow and soot"
            ),
            power_or_tech_rules=(
                "Chronolith (Cinderstone) amber-glowing mineral crystals that record knowledge, "
                "copy memories with 10 percent fidelity loss per transfer, project history through brass lenses, "
                "teach skills, and burn as industrial heating fuel turning irreversibly into inert white ash"
            ),
            visual_tone=(
                "Unreal Engine 5 stylized 3D game cutscene still, Zenless Zone Zero 3D character model aesthetics, "
                "lineless smooth 3D anime-stylized adult character rendering with soft subsurface scattering, "
                "luminous stylized 3D eyes, sculptural multi-layered 3D hair with specular sheen, ultra-detailed PBR "
                "wool canvas brass and dark mahogany textures, dramatic warm amber tungsten rim lighting against deep "
                "Prussian-blue shadows, cinematic shallow bokeh depth of field"
            ),
            color_palette_hex=["#242830", "#C98A3E", "#8F3D2E", "#D9D2C5", "#4B5D67"],
            forbidden_elements=(
                "lowres, bad anatomy, bad hands, worst quality, low quality, low score, bad score, "
                "2D black ink outlines, thick black comic lineart, flat cel shading, two-tone shadows, "
                "chibi, super deformed, loli, shota, childish, cartoon, doodle, sketch, "
                "character sheet, reference sheet, multiple views, grid, split screen, comic, 4koma, collage, "
                "multiple boys, multiple girls, crowd, snow indoors, snow on furniture, snow on seats, frost inside, "
                "lens flare, bloom, glare, blinding light, overexposed, harsh backlight, glowing aura, glowing particles, "
                "floating embers, fire sparks, energy ribbons, light rays, god rays, glossy, shiny, high contrast, dazzling, "
                "photorealistic, 3d cgi, cyberpunk, neon, watermark, signature, text, blurry"
            ),
            lut_preset="chronolith_35mm_fma",
            bgm_preset="bgm_chronolith_winter",
            training_lighting_palette=[
                "soft diffused indoor lamp light",
                "muted overcast winter daylight",
                "gentle warm table lamp shadows",
                "soft matte twilight outdoors",
                "even overcast morning light on stone",
                "calm low-contrast workshop light",
                "muted dim corridor lantern light",
                "soft flat daylight without glare",
                "gentle warm hearth shadows",
                "cool muted slate overcast sky",
                "soft amber crystal light without bloom",
                "calm warm tungsten evening light",
            ],
        ),
        characters=[
            CharacterProfile(
                character_id="char_linche",
                name="林彻",
                trigger_token="ch_linche",
                personality=CharacterPersonality(
                    archetype="pragmatic_craftsman",
                    traits=["observant", "compassionate", "technically honest"],
                    speech_style="concise, practical, direct problem-solving",
                    default_emotion="calm",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-YunxiNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1boy",
                    hair="24yo youthful sleek 3D stylized anime young man, clean-shaven angular jaw, tousled layered dark brown 3D hair with specular sheen",
                    eyes="vivid sharp amber stylized 3D eyes with crisp corneal catchlight, focused determined gaze",
                    outfit="tailored dark olive-khaki waxed canvas field coat with PBR seam stitching and leather straps, rich burgundy-crimson knitted wool scarf",
                    distinctive_marks="small antique brass jeweler lens clipped flat inside coat breast pocket",
                    palette_hex=["#5C4E3C", "#7D2E28", "#C98A3E"],
                ),
            ),
            CharacterProfile(
                character_id="char_holden",
                name="霍尔德",
                trigger_token="ch_holden",
                personality=CharacterPersonality(
                    archetype="rational_coordinator",
                    traits=["composed", "polite", "data-driven pragmatist"],
                    speech_style="measured, transparent, respectful even in disagreement",
                    default_emotion="calm",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-YunjianNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1boy",
                    hair="38yo mature sleek 3D stylized man, defined gaunt cheekbones, subtle crow's-feet, swept-back dark hair with silver-streaked temples, neat trimmed jaw stubble",
                    eyes="piercing cool grey stylized 3D eyes, calm stern authority",
                    outfit="structured charcoal-black wool military greatcoat with brushed brass buttons and epaulets, dark waistcoat, crisp white collar, black silk tie",
                    distinctive_marks="composed commanding presence",
                    palette_hex=["#2B3038", "#A3824A", "#D6CFC4"],
                ),
            ),
            CharacterProfile(
                character_id="char_sulan",
                name="苏岚",
                trigger_token="ch_sulan",
                personality=CharacterPersonality(
                    archetype="rail_courier_mechanic",
                    traits=["sharp-minded", "swift", "forthright"],
                    speech_style="crisp, energetic, zero hesitation",
                    default_emotion="alert",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-XiaoyiNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1girl",
                    hair="young woman, short brown ponytail",
                    eyes="sharp hazel eyes",
                    outfit="brown leather courier jacket, canvas satchel",
                    distinctive_marks="brass goggles on forehead",
                    palette_hex=["#6B442E", "#B68D4C", "#3A464E"],
                ),
            ),
            CharacterProfile(
                character_id="char_stoker",
                name="老烧炉工",
                trigger_token="ch_stoker",
                personality=CharacterPersonality(
                    archetype="veteran_furnace_tender",
                    traits=["stoic", "kind-hearted", "resigned yet hopeful"],
                    speech_style="hoarse, unhurried, plainspoken",
                    default_emotion="gentle",
                    voice_language="zh-CN",
                    voice_preset="zh-CN-YunyangNeural",
                ),
                appearance=CharacterAppearance(
                    gender_tag="1boy",
                    hair="older man, grey hair under wool cap",
                    eyes="weathered brown eyes",
                    outfit="soot-stained heavy work apron, grey sweater",
                    distinctive_marks="calloused hands",
                    palette_hex=["#3C3A38", "#706B65", "#C98A3E"],
                ),
            ),
        ],
        scenes=[
            SceneSpec(
                scene_id="scene_ash_station",
                name="灰烬驿站",
                environment="snowy medieval stone railway viaduct, rusted iron trusses, steam locomotive, glowing amber oil lanterns",
                lighting="glowing amber oil lanterns against cold slate winter snow",
                time_of_day="snowstorm_night",
            ),
            SceneSpec(
                scene_id="scene_brass_shop",
                name="老黄铜映镜铺",
                environment="warm wooden repair workshop, brass optical lenses, shelves of glowing amber crystals, gaslamp",
                lighting="warm brass gaslight and soft amber crystal glow on wooden workbench",
                time_of_day="night",
            ),
            SceneSpec(
                scene_id="scene_white_furnace",
                name="白灰大炉",
                environment="towering riveted iron furnace tower in winter blizzard, swirling white ash, iron catwalks, roaring steam",
                lighting="intense amber furnace mouth glow clashing with cold steel-blue winter mist",
                time_of_day="snowstorm_night",
            ),
            SceneSpec(
                scene_id="scene_broken_bridge",
                name="断桥矿坑口",
                environment="ruined stone suspension bridge with iron cables over foggy canyon, mine entrance",
                lighting="cold pale dawn mist with warm lantern markers along the mine trestle",
                time_of_day="dawn",
            ),
            SceneSpec(
                scene_id="scene_train_dining",
                name="蒸汽快车餐车",
                environment=(
                    "ornate vintage dark mahogany steam train dining car interior at night, richly grained wood paneling, "
                    "red leather booths, ribbed brass twin wall sconces, polished wooden dining table with single-handle white porcelain "
                    "black tea cups on saucers and leather geological ledger, arched side train windows showing passing dark pine forest "
                    "silhouettes under a deep Prussian-blue starry night sky, solid dark mahogany wood paneling bulkhead"
                ),
                lighting=(
                    "warm tungsten rays from ribbed brass wall sconces with delicate volumetric dust motes, "
                    "balanced deep cinematic shadows, cool Prussian-blue starry night glow outside arched side windows"
                ),
                time_of_day="night",
            ),
        ],
        story_seed=(
            "During a fatal winter snowstorm, apprentice chronolith repairman Linche saves an old stoker's cracked "
            "memory crystal before meeting Imperial Coordinator Holden over hot black tea, where both rational men "
            "lay their depletion ledgers and mysterious 30-percent upper-city energy loss on the table."
        ),
        target_platform="horizontal_anime_16_9",
        target_duration_sec=48,
    )
