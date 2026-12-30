/* ==========================================================================
   STYLE AI — Home Page Data Catalog
   ========================================================================== */

export const NAV_LINKS = [
  { label: 'Home', href: '#hero', route: '/' },
  { label: 'Men', href: '#categories', route: '/men' },
  { label: 'Women', href: '#categories', route: '/women' },
  { label: 'New Arrivals', href: '#trending', route: '/new-arrivals' },
  { label: 'Collections', href: '#collections', route: '/collections' },
  { label: 'Virtual Try-On', href: '#virtual-try-on', route: '/virtual-try-on' },
];

export const CATEGORIES = [
  {
    id: 'women',
    title: "Women's Couture",
    subtitle: 'Architectural silhouettes & bias-cut silk',
    itemCount: '148 Pieces',
    tag: 'Atelier Edit',
    image: '/images/cat-women.jpg',
  },
  {
    id: 'men',
    title: 'Menswear Tailoring',
    subtitle: 'Savile-precision cashmere & wool suiting',
    itemCount: '112 Pieces',
    tag: 'Bespoke Cut',
    image: '/images/cat-men.jpg',
  },
  {
    id: 'outerwear',
    title: 'Avant Outerwear',
    subtitle: 'Full-grain leather & structured overcoats',
    itemCount: '64 Pieces',
    tag: 'Season 04',
    image: '/images/cat-outerwear.jpg',
  },
  {
    id: 'accessories',
    title: 'Fine Accessories',
    subtitle: 'Italian box-calf leather & 18k accents',
    itemCount: '86 Pieces',
    tag: 'Artisanal',
    image: '/images/cat-accessories.jpg',
  },
];

export const EXCLUSIVE_COLLECTIONS = [
  {
    id: 'obsidian-atelier',
    number: '01',
    title: 'Obsidian Atelier',
    subtitle: 'Sculptural Black Wool & Silk',
    pieces: '24 Looks',
    image: '/images/col-obsidian-atelier.jpg',
  },
  {
    id: 'gilded-soiree',
    number: '02',
    title: 'Gilded Soirée',
    subtitle: 'Black-Tie Evening Couture',
    pieces: '18 Looks',
    image: '/images/col-gilded-soiree.jpg',
  },
  {
    id: 'savile-noir',
    number: '03',
    title: 'Savile Noir',
    subtitle: 'Double-Breasted Tailoring',
    pieces: '32 Looks',
    image: '/images/col-savile-noir.jpg',
  },
  {
    id: 'cashmere-sanctuary',
    number: '04',
    title: 'Ivory & Shearling',
    subtitle: 'Sculpted Winter Outerwear',
    pieces: '21 Looks',
    image: '/images/col-cashmere-sanctuary.jpg',
  },
  {
    id: 'avant-trench',
    number: '05',
    title: 'Avant-Garde Trench',
    subtitle: 'Storm-Flap Leather & Gabardine',
    pieces: '16 Looks',
    image: '/images/col-avant-trench.jpg',
  },
  {
    id: 'silk-drape',
    number: '06',
    title: 'Silk & Drape',
    subtitle: 'Fluid Champagne Bias Cuts',
    pieces: '22 Looks',
    image: '/images/col-silk-drape.jpg',
  },
  {
    id: 'sculpted-footwear',
    number: '07',
    title: 'Sculpted Footwear',
    subtitle: 'Milanese Hand-Lasted Leather',
    pieces: '28 Pairs',
    image: '/images/col-sculpted-footwear.jpg',
  },
  {
    id: 'maison-leather',
    number: '08',
    title: 'Maison Leather Goods',
    subtitle: 'Structured Box-Calf Silhouettes',
    pieces: '19 Pieces',
    image: '/images/col-maison-leather.jpg',
  },
  {
    id: 'heritage-gold',
    number: '09',
    title: 'Heritage Eyewear & Gold',
    subtitle: 'Japanese Acetate & 18k Rim',
    pieces: '15 Pieces',
    image: '/images/col-heritage-gold.jpg',
  },
  {
    id: 'midnight-resort',
    number: '10',
    title: 'Midnight Resort',
    subtitle: 'Weightless Linen & Silk Separates',
    pieces: '26 Looks',
    image: '/images/col-midnight-resort.jpg',
  },
];

export const TRENDING_PRODUCTS = [
  {
    id: 'aurelia-trench',
    name: 'Aurelia Silk-Wool Trench',
    category: 'Outerwear',
    price: 1480,
    badge: 'AI Fit 99%',
    fabric: '70% Virgin Wool, 30% Mulberry Silk',
    sizes: ['XS', 'S', 'M', 'L'],
    colors: ['#0B0B0B', '#2A2622'],
    image: '/images/prod-1.jpg',
  },
  {
    id: 'savile-blazer',
    name: 'Noir Savile Double Blazer',
    category: 'Menswear',
    price: 1250,
    badge: 'Bestseller',
    fabric: '100% Super 150s Barathea Wool',
    sizes: ['S', 'M', 'L', 'XL'],
    colors: ['#0B0B0B', '#1F2421'],
    image: '/images/prod-2.jpg',
  },
  {
    id: 'elysian-gown',
    name: 'Elysian Bias-Cut Satin Gown',
    category: "Women's Couture",
    price: 1890,
    badge: 'Limited Edition',
    fabric: '100% Como Liquid Silk Charmeuse',
    sizes: ['XS', 'S', 'M', 'L'],
    colors: ['#0B0B0B', '#C6A15B'],
    image: '/images/products/elysian-gown.jpg',
  },
  {
    id: 'valen-knit',
    name: 'Valen Sage Military Jacket',
    category: 'Outerwear',
    price: 780,
    badge: 'New Arrival',
    fabric: 'Structured Cotton-Wool Twill',
    sizes: ['XS', 'S', 'M', 'L', 'XL'],
    colors: ['#58664D', '#171717'],
    image: '/images/prod-4.jpg',
  },
  {
    id: 'maison-tote',
    name: 'Maison Two-Tone Atelier Bag',
    category: 'Leather Goods',
    price: 1120,
    badge: 'Atelier Craft',
    fabric: 'Calfskin & Brushed Ring Hardware',
    sizes: ['One Size'],
    colors: ['#0B0B0B', '#6A1B21'],
    image: '/images/prod-5.jpg',
  },
  {
    id: 'solenne-boot',
    name: 'Solenne Noir Leather Boots & Dress',
    category: 'Footwear',
    price: 890,
    badge: 'AI Fit 98%',
    fabric: 'Supple Lambskin & Sculpted Sole',
    sizes: ['37', '38', '39', '40', '41'],
    colors: ['#0B0B0B'],
    image: '/images/prod-6.jpg',
  },
  {
    id: 'kensington-trousers',
    name: 'Emerald & Noir Belted Midi',
    category: "Women's Couture",
    price: 1340,
    badge: 'Runway Edit',
    fabric: 'Split-Tone Nappa Leather & Zip Detail',
    sizes: ['XS', 'S', 'M', 'L'],
    colors: ['#184E45', '#0B0B0B'],
    image: '/images/prod-7.jpg',
  },
  {
    id: 'atelier-shearling',
    name: 'Atelier Biker Leather Jacket',
    category: 'Outerwear',
    price: 2150,
    badge: 'Runway Piece',
    fabric: 'Full-Grain Lambskin & Silver Hardware',
    sizes: ['XS', 'S', 'M', 'L'],
    colors: ['#0B0B0B'],
    image: '/images/prod-8.jpg',
  },
];

export const HOW_IT_WORKS_STEPS = [
  {
    step: '01',
    title: 'Calibrate Your Fit Profile',
    description:
      'Enter your height, build, and drape preference—or let our Smart Size Finder compute your exact shoulder, chest, and waist proportions in seconds.',
    metric: '14 Biometric Points',
  },
  {
    step: '02',
    title: 'Curate With AI Styling',
    description:
      'Our AI Fashion Assistant pairs runway silhouettes, fabrics, and accessories tuned to your occasion, climate, and personal aesthetic.',
    metric: 'Bespoke Lookbooks',
  },
  {
    step: '03',
    title: 'Preview On Your Digital Twin',
    description:
      'Inspect real-time fabric drape, hemline balance, and tailored fit on a full-body luxury avatar before your piece leaves the atelier.',
    metric: '99.2% Fit Confidence',
  },
  {
    step: '04',
    title: 'White-Glove Atelier Delivery',
    description:
      'Receive your numbered garment in our signature obsidian-and-gold garment vault with complimentary tailored hem adjustments.',
    metric: '48h Global Express',
  },
];

export const AI_ASSISTANT_PRESETS = [
  {
    id: 'gala',
    prompt: 'Black-tie gallery opening in Milan — sharp, understated gold accents',
    reply:
      'For an evening gallery opening in Milan, anchor your silhouette with the Elysian Bias-Cut Satin Gown paired with the Solenne Noir Leather Boots & Dress edit and Maison Two-Tone Atelier Bag for sculptural restraint.',
    recommendedIds: ['elysian-gown', 'solenne-boot', 'maison-tote'],
    fitNote: 'Recommended drape: True to size with a 2 cm heel clearance.',
  },
  {
    id: 'boardroom',
    prompt: 'Executive autumn wardrobe — tailored menswear & outerwear that travels effortlessly',
    reply:
      'Build around structured tailoring: pair the Noir Savile Double Blazer with the Emerald & Noir Belted Midi or layer the Valen Sage Military Jacket for crisp architectural authority.',
    recommendedIds: ['savile-blazer', 'kensington-trousers', 'valen-knit'],
    fitNote: 'Recommended drape: Structured shoulder, tapered silhouette.',
  },
  {
    id: 'winter-statement',
    prompt: 'Architectural winter coat look for cold city evenings',
    reply:
      'The Aurelia Silk-Wool Trench delivers clean vertical elongation over structured layers, while the Atelier Biker Leather Jacket adds tactile lambskin contrast for after-hours.',
    recommendedIds: ['aurelia-trench', 'valen-knit', 'atelier-shearling'],
    fitNote: 'Recommended drape: Size up only if layering over heavy suiting.',
  },
];

export const CUSTOMER_REVIEWS = [
  {
    id: 'rev-1',
    name: 'Camille Laurent',
    location: 'Paris, France',
    role: 'Art Director',
    rating: 5,
    verifiedFit: '99% AI Size Match · Size S',
    purchased: 'Aurelia Silk-Wool Trench',
    quote:
      'The Smart Size Finder recommended an S when I normally hesitate between sizes. The shoulder line and sleeve pitch arrived fitting like a private atelier fitting on Rue Saint-Honoré.',
  },
  {
    id: 'rev-2',
    name: 'Julian Vance',
    location: 'New York, USA',
    role: 'Architectural Partner',
    rating: 5,
    verifiedFit: '98% AI Size Match · Size M',
    purchased: 'Noir Savile Double Blazer',
    quote:
      'Every detail—from the brushed gold lapel hardware to the Barathea wool drape—feels extraordinary. STYLE AI eliminated the guesswork of ordering tailored suiting online.',
  },
  {
    id: 'rev-3',
    name: 'Elena Rostova',
    location: 'Milan, Italy',
    role: 'Fashion Editor',
    rating: 5,
    verifiedFit: '100% AI Size Match · Size XS',
    purchased: 'Elysian Bias-Cut Satin Gown',
    quote:
      'Using the AI Assistant to build an entire evening capsule saved hours. The silk charmeuse moves like liquid obsidian, and the packaging itself belongs in a gallery.',
  },
];
